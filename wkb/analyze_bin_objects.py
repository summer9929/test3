# -*- coding: utf-8 -*-
"""
从 Odin1 bin 点云 (Nx4: x,y,z,intensity, 机身系) 判断前方物体的位置与距离。
流程: 体素降采样 -> RANSAC 地面剔除 -> 体素连通域聚类 -> 每簇位置/距离/尺寸/强度。
输出: 控制台表格 + 俯视 BEV 图 + 3D 散点图 + 聚类中心 CSV（全部写 wkb/）。
"""
import os
import numpy as np
from scipy import ndimage as ndi

BIN = r"E:\Axiangmu\DeepLabV3Plus-Pytorch-master\results\testing\810693527685.bin"
OUT = r"E:\Axiangmu\DeepLabV3Plus-Pytorch-master\wkb"
VOX_DOWN = 0.05        # 降采样体素 (m)
VOX_CLUSTER = 0.20     # 聚类体素 (m)
GROUND_TOL = 0.10      # 地面平面内点容差 (m)
MIN_PTS = 15           # 一簇最少点数（降采样后）


def ransac_ground(pts, iters=300, tol=GROUND_TOL):
    """在 (x 前, y 左, z 上) 机身系里拟合地面平面，返回内点掩码。地面 z 应接近常数。"""
    n = len(pts)
    best = None
    for _ in range(iters):
        i = np.random.choice(n, 3, replace=False)
        a, b, c = pts[i]
        v1, v2 = b - a, c - a
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal /= norm
        if abs(normal[2]) < 0.8:      # 地面法向应主要沿 +z
            continue
        dist = np.abs((pts - a) @ normal)
        inl = dist < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    return best


def cluster_voxel(pts, vox):
    """体素网格 + 3D 26 连通域标记，返回每个点的簇 id（0=未归类）。"""
    mn = pts.min(0) - vox
    idx = ((pts - mn) / vox).astype(np.int64)
    shape = idx.max(0) + 2
    flat = np.ravel_multi_index(idx.T, shape)
    occ = np.zeros(int(np.prod(shape)), dtype=np.int32)
    occ[flat] = 1
    grid = occ.reshape(shape)
    lab, nlab = ndi.label(grid, structure=np.ones((3, 3, 3)))
    return lab.reshape(-1)[flat]


def main():
    raw = np.fromfile(BIN, dtype=np.float32).reshape(-1, 4)
    pts = raw[:, :3]
    it = raw[:, 3]

    # 1) 体素降采样（保留强度均值）
    mn = pts.min(0) - VOX_DOWN
    vidx = ((pts - mn) / VOX_DOWN).astype(np.int64)
    uni, inv = np.unique(vidx, axis=0, return_inverse=True)
    ds = np.zeros((len(uni), 3)); dsi = np.zeros(len(uni))
    for k in range(len(uni)):
        m = inv == k
        ds[k] = pts[m].mean(0)
        dsi[k] = it[m].mean()
    print("原始 %d 点 -> 降采样 %d 点" % (len(pts), len(ds)))

    # 2) RANSAC 地面剔除
    ground = ransac_ground(ds)
    obst = ~ground
    print("地面内点 %d，障碍候选 %d" % (ground.sum(), obst.sum()))
    obs = ds[obst]
    obsi = dsi[obst]

    # 3) 体素聚类
    labels = cluster_voxel(obs, VOX_CLUSTER)
    ground_z = float(np.median(ds[ground][:, 2]))   # 地面（机身系 z）
    clusters = []
    for c in np.unique(labels):
        if c == 0:
            continue
        m = labels == c
        if m.sum() < MIN_PTS:
            continue
        p = obs[m]
        clusters.append(dict(
            x=float(p[:, 0].mean()), y=float(p[:, 1].mean()), z=float(p[:, 2].mean()),
            n=int(m.sum()),
            xmin=float(p[:, 0].min()), xmax=float(p[:, 0].max()),
            ymin=float(p[:, 1].min()), ymax=float(p[:, 1].max()),
            zmin=float(p[:, 2].min()), zmax=float(p[:, 2].max()),
            intensity=float(obsi[m].mean())))

    # 过滤地面残留：只保留高出地面 0.35 m 以上的物体
    for c in clusters:
        c["h_above_ground"] = c["zmax"] - ground_z
    objects = [c for c in clusters if c["h_above_ground"] > 0.35]
    objects.sort(key=lambda c: c["x"])

    print("地面估计 z = %.2f m（机身系，即传感器离地约 %.2f m）" % (ground_z, -ground_z))
    print("\n=== 前方物体（按前向距离由近到远，已剔除地面残留）===")
    print("%-4s %8s %8s %8s %8s %8s %8s %8s %6s %7s" %
          ("ID", "前向x(m)", "横向y(m)", "径向(m)", "中心高z", "长x", "宽y", "高z", "点数", "强度"))
    for i, c in enumerate(objects, 1):
        print("%-4d %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %6d %7.1f" %
              (i, c["x"], c["y"], np.hypot(c["x"], c["y"]), c["z"],
               c["xmax"] - c["xmin"], c["ymax"] - c["ymin"], c["zmax"] - c["zmin"],
               c["n"], c["intensity"]))

    # 4) 导出聚类中心 CSV
    csv = os.path.join(OUT, "810693527685_objects.csv")
    with open(csv, "w", encoding="utf-8") as f:
        f.write("id,x_m,y_m,radial_m,z_m,dx_m,dy_m,dz_m,n_points,intensity\n")
        for i, c in enumerate(objects, 1):
            f.write("%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.1f\n" %
                    (i, c["x"], c["y"], np.hypot(c["x"], c["y"]), c["z"],
                     c["xmax"] - c["xmin"], c["ymax"] - c["ymin"], c["zmax"] - c["zmin"],
                     c["n"], c["intensity"]))

    # 5) 可视化（俯视 BEV + 3D）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    cmap = plt.get_cmap("tab20")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    ax = axes[0]
    ax.scatter(obs[:, 0], obs[:, 1], s=1, c="lightgray", alpha=0.5)
    for i, c in enumerate(objects, 1):
        col = cmap((i - 1) % 20)
        ax.scatter(c["x"], c["y"], s=90, c=[col], edgecolors="k", zorder=3)
        ax.text(c["x"] + 0.4, c["y"], "%.1fm" % c["x"], fontsize=9, color=col, weight="bold")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    for d in (5, 10, 15, 20, 25):
        ax.add_patch(plt.Circle((0, 0), d, fill=False, ls="--", lw=0.5, color="gray"))
    ax.set_xlim(-2, 26); ax.set_ylim(-12, 12)
    ax.set_aspect("equal"); ax.set_xlabel("前向 x (m)"); ax.set_ylabel("左向 y (m)")
    ax.set_title("俯视 BEV：前方物体位置（圈=距离 5/10/15/20/25 m）")

    ax3 = axes[1]
    ax3.scatter(obs[:, 0], obs[:, 2], s=1, c="lightgray", alpha=0.5)
    for i, c in enumerate(objects, 1):
        col = cmap((i - 1) % 20)
        ax3.scatter(c["x"], c["z"], s=90, c=[col], edgecolors="k")
        ax3.text(c["x"] + 0.4, c["z"], "%.1fm" % c["x"], fontsize=9, color=col, weight="bold")
    ax3.set_xlim(-2, 26); ax3.set_xlabel("前向 x (m)"); ax3.set_ylabel("高度 z (m)")
    ax3.set_title("侧视：前方物体高度分布")
    plt.tight_layout()
    fig_path = os.path.join(OUT, "810693527685_objects.png")
    fig.savefig(fig_path, dpi=110)
    print("\n[saved] %s\n[saved] %s" % (fig_path, csv))


if __name__ == "__main__":
    main()
