"""Build camera-frame 3D semantic point cloud from binary ODIN1 mask + aligned depth."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

DEPTH_SCALE = 256.0
TRAV_COLOR = (0, 200, 0)      # 可通行
OBST_COLOR = (220, 30, 30)    # 不可通行


def load_calibration(path):
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    cam = doc["cam_0"]
    K = np.array([[cam["A11"], cam["A12"], cam["u0"]],
                  [0.0,       cam["A22"], cam["v0"]],
                  [0.0,       0.0,       1.0]], dtype=np.float64)
    pre = doc.get("segmentation_preprocessing", {})
    crop = tuple(pre.get("crop_box_ltrb", (160, 104, 1440, 1192)))
    return cam, K, crop


def _pixel_grid(h, w):
    v, u = np.mgrid[0:h, 0:w]          # 整数索引即像素中心
    return u.astype(np.float64), v.astype(np.float64)


def backproject_pinhole(depth, K):
    h, w = depth.shape
    u, v = _pixel_grid(h, w)
    fx, s, cx = K[0, 0], K[0, 1], K[0, 2]
    fy, cy = K[1, 1], K[1, 2]
    yn = (v - cy) / fy
    xn = (u - cx - s * yn) / fx
    X = xn * depth
    Y = yn * depth
    return np.stack([X, Y, depth], axis=-1).astype(np.float32)


def _fishpoly(theta, k):
    t2 = theta * theta
    return theta * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] +
                t2 * (k[3] + t2 * (k[4] + t2 * k[5]))))))

def _fishpoly_d(theta, k):
    t2 = theta * theta
    return (1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] +
            t2 * (9 * k[3] + t2 * (11 * k[4] + t2 * 13 * k[5]))))))


def backproject_fishpoly(depth, cam, iters=12):
    """按常见 FishPoly 定义实现；务必与标定工具源码核对。"""
    h, w = depth.shape
    u, v = _pixel_grid(h, w)
    fx, s, cx = cam["A11"], cam["A12"], cam["u0"]
    fy, cy = cam["A22"], cam["v0"]
    xd = (u - cx - s * (v - cy) / fy) / fx
    yd = (v - cy) / fy
    rd = np.hypot(xd, yd)
    k = [cam[f"k{i}"] for i in range(2, 8)]
    theta = np.minimum(rd, np.pi / 2 * 0.999)     # 初值
    for _ in range(iters):
        f = _fishpoly(theta, k) - rd
        df = _fishpoly_d(theta, k)
        theta -= f / np.maximum(df, 1e-8)
    r = np.tan(theta)
    scale = np.where(rd > 1e-8, r / np.maximum(rd, 1e-8), 1.0)
    X = xd * scale * depth
    Y = yd * scale * depth
    return np.stack([X, Y, depth], axis=-1).astype(np.float32)


def read_depth_crop(path, crop):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim != 2 or raw.dtype != np.uint16:
        raise ValueError("需要单通道 uint16 深度 PNG")
    l, t, r, b = crop
    if raw.shape != (b - t, r - l):
        if not (0 <= l < r <= raw.shape[1] and 0 <= t < b <= raw.shape[0]):
            raise ValueError(f"深度图尺寸 {raw.shape} 无法应用裁剪框 {crop}")
        raw = raw[t:b, l:r]
    depth = raw.astype(np.float32) / DEPTH_SCALE
    valid = raw > 0
    return depth, valid


def read_mask(path, target_hw):
    with Image.open(path) as im:
        mask = np.asarray(im)  # P 模式保留类别索引
    if mask.ndim != 2:
        raise ValueError("需要 raw 类别 mask（0/1 或 0/255），不要用彩色 overlay")
    if mask.shape != target_hw:
        mask = cv2.resize(mask, (target_hw[1], target_hw[0]),
                          interpolation=cv2.INTER_NEAREST)
    ids = np.unique(mask)
    if not (np.isin(ids, [0, 1]).all() or np.isin(ids, [0, 255]).all()):
        raise ValueError(f"需要二分类掩码，实际类别为 {ids}")
    if mask.max() > 1:
        mask = (mask > 0).astype(np.uint8)
    return mask


def write_ply(path, xyz, rgb, label):
    n = len(xyz)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar label\nend_header\n"
    )
    data = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                              ("red", "u1"), ("green", "u1"),
                              ("blue", "u1"), ("label", "u1")])
    data["x"], data["y"], data["z"] = xyz.T
    data["red"], data["green"], data["blue"] = rgb.T
    data["label"] = label
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def build(rgb_path, depth_path, mask_path, calib_path, out_ply,
          mode="pinhole", z_min=0.2, z_max=30.0):
    cam, K, crop = load_calibration(calib_path)
    l, t, r, b = crop
    h_out, w_out = b - t, r - l

    depth, valid = read_depth_crop(depth_path, crop)
    mask = read_mask(mask_path, (h_out, w_out))

    if mode == "pinhole":
        pts = backproject_pinhole(depth, K)
    elif mode == "fishpoly":
        pts = backproject_fishpoly(depth, cam)
    else:
        raise ValueError(mode)

    keep = valid & np.isfinite(pts).all(-1)
    keep &= (pts[..., 2] >= z_min) & (pts[..., 2] <= z_max)
    # 可选：剔除深度不连续处的飞点（语义边界也更干净）
    # keep &= cv2.medianBlur((depth * 1000).astype(np.uint16), 3) > 0

    xyz = pts[keep]
    labels = mask[keep]
    colors = np.where(labels[:, None] == 1, TRAV_COLOR, OBST_COLOR).astype(np.uint8)

    # 如果想把原 RGB 颜色一起写入，用裁剪后的 rgb 图取对应像素即可：
    # rgb = cv2.imread(rgb_path)[t:b, l:r][keep][..., ::-1]

    write_ply(out_ply, xyz, colors, labels)
    print(f"saved {len(xyz)} points -> {out_ply}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=False)
    ap.add_argument("--depth", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--calib", default="calib_1280x1088.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["pinhole", "fishpoly"], default="pinhole")
    a = ap.parse_args()
    build(a.rgb, a.depth, a.mask, a.calib, a.out, a.mode)
