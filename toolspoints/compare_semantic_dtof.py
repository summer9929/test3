"""Compare a pinhole-backprojected ODIN1 semantic cloud to native dToF returns.

Run with --help. Inputs use metres. Tcl_0 maps native to camera coordinates.
The fixed calibration is evaluated without fitting to the observed clouds.
Dependencies: numpy, scipy, matplotlib, PyYAML.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.spatial import cKDTree
import yaml


ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "results/testing/810693527685"
TYPES = {"float": "f4", "double": "f8", "uchar": "u1", "char": "i1",
         "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4"}


def read_ply(path):
    """Read vertex-first binary little-endian PLY with scalar vertex properties."""
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"Missing PLY signature: {path}")
        fields, element, count, fmt = [], None, None, None
        for line in stream:
            words = line.decode("ascii").split()
            if words == ["end_header"]:
                break
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1:]
            elif words[0] == "element":
                element = words[1]
                if count is None:
                    if element != "vertex":
                        raise ValueError("Expected vertex as the first element")
                    count = int(words[2])
            elif words[0] == "property" and element == "vertex":
                if len(words) != 3 or words[1] not in TYPES:
                    raise ValueError(f"Unsupported vertex property: {words}")
                fields.append((words[2], "<" + TYPES[words[1]]))
        else:
            raise ValueError(f"Incomplete PLY header: {path}")
        if fmt != ["binary_little_endian", "1.0"] or not count or count < 0:
            raise ValueError(f"Expected nonempty binary little-endian PLY: {path}")
        vertices = np.fromfile(stream, dtype=fields, count=count)
        if len(vertices) != count:
            raise ValueError(f"Truncated vertex data: {path}")
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")]).astype(float)
    return xyz, vertices


def visible_pixels(xyz, cam, z_min, z_max):
    """Return nearest Z at each rounded pixel (integer pixel centres)."""
    finite = np.isfinite(xyz).all(axis=1)
    ids = np.flatnonzero(finite & (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max))
    x, y, z = xyz[ids].T
    u = np.rint((cam["A11"] * x + cam["A12"] * y) / z + cam["u0"])
    v = np.rint(cam["A22"] * y / z + cam["v0"])
    w, h = cam["image_width"], cam["image_height"]
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ids = ids[inside]
    pixel = v[inside].astype(int) * w + u[inside].astype(int)
    order = np.lexsort((xyz[ids, 2], pixel))
    pixels, first = np.unique(pixel[order], return_index=True)
    counts = dict(total=len(xyz), finite=int(finite.sum()), depth_gate=len(z),
                  inside_crop=len(ids), visible_pixels=len(pixels))
    return ids[order[first]], pixels, counts


def statistics(values):
    if not len(values):
        return {"n": 0}
    absolute = np.abs(values)
    return dict(n=len(values), mean_m=float(np.mean(values)),
                mae_m=float(absolute.mean()), median_m=float(np.median(values)),
                median_abs_m=float(np.median(absolute)),
                rmse_m=float(np.sqrt(np.mean(values ** 2))),
                p95_abs_m=float(np.percentile(absolute, 95)),
                max_abs_m=float(absolute.max()),
                fraction_within_5cm=float(np.mean(absolute <= 0.05)),
                fraction_within_10cm=float(np.mean(absolute <= 0.10)))


def plot(path, sem, native, pixels, dz, n_to_s, s_to_n, w, h):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    top, spatial, distribution, trend = axes.flat
    # Deterministic display sample only; every statistic uses all eligible points.
    rng = np.random.default_rng(0)
    sample = sem[rng.choice(len(sem), min(35000, len(sem)), replace=False)]
    top.scatter(sample[:, 0], sample[:, 2], s=1, c="0.72", label="Semantic (display sample)")
    top.scatter(native[:, 0], native[:, 2], s=1, marker="x", linewidths=.35,
                c="#00649a", label="Native (all visible)")
    top.set(xlabel="Camera X (m)", ylabel="Camera Z (m)", title="Top view after calibration")
    top.set_aspect("equal", adjustable="datalim")
    top.legend(fontsize=8, markerscale=4)
    lim = max(float(np.percentile(np.abs(dz), 95)), .001)
    m = spatial.scatter(pixels % w, pixels // w, c=dz, cmap="RdBu_r",
                        norm=Normalize(-lim, lim), s=3, linewidths=0)
    spatial.set(xlim=(-.5, w-.5), ylim=(h-.5, -.5), aspect="equal",
                xlabel="Crop u (px)", ylabel="Crop v (px)", title="Matched pixels only")
    fig.colorbar(m, ax=spatial, extend="both", label="Semantic Z − native Z (m)")
    for values, name, style in [(n_to_s, "Native to semantic", "-"),
                                (s_to_n, "Semantic to native", "--"),
                                (np.abs(dz), "Same-pixel |ΔZ|", ":")]:
        ordered = np.sort(values)
        ranks = np.linspace(0, len(values)-1, min(len(values), 3000)).astype(int)
        distribution.plot(ordered[ranks], (ranks+1)/len(values), style, label=name)
    distribution.set_xscale("symlog", linthresh=.001)
    distribution.set(xlabel="Distance (m; log beyond 1 mm)", ylabel="Cumulative fraction",
                     title="Error distribution", ylim=(0, 1.02))
    distribution.legend(fontsize=8)
    trend.hist(dz, bins=100, color="#00649a")
    trend.axvline(0, color="black", lw=.8)
    trend.set_yscale("log")
    trend.set(xlabel="Semantic Z − native Z (m)", ylabel="Pixel count (log scale)",
              title="Signed depth residuals · full range")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic", type=Path, default=FRAME.with_name(FRAME.name + "_semantic.ply"))
    parser.add_argument("--native", type=Path, default=FRAME.with_suffix(".ply"))
    parser.add_argument("--calib", type=Path, default=ROOT / "segdataodin/calib_1280x1088.yaml")
    parser.add_argument("--out-dir", type=Path, help="Default: <native stem>_comparison next to native PLY")
    parser.add_argument("--z-min", type=float, default=.2)
    parser.add_argument("--z-max", type=float, default=30.)
    args = parser.parse_args()
    if not 0 < args.z_min < args.z_max < float("inf"):
        parser.error("Expected 0 < z-min < z-max < infinity")
    calib = yaml.safe_load(args.calib.read_text(encoding="utf-8"))
    cam = calib["cam_0"]
    transform = np.asarray(calib["Tcl_0"], dtype=float).reshape(4, 4)
    semantic, vertices = read_ply(args.semantic)
    raw, _ = read_ply(args.native)
    camera = raw @ transform[:3, :3].T + transform[:3, 3]
    si, sp, sc = visible_pixels(semantic, cam, args.z_min, args.z_max)
    ni, npix, nc = visible_pixels(camera, cam, args.z_min, args.z_max)
    pixels, ii, jj = np.intersect1d(sp, npix, assume_unique=True, return_indices=True)
    if not len(pixels):
        raise ValueError(f"No shared pixels. Check calibration, frame and units: {sc}, {nc}")
    sem, native = semantic[si], camera[ni]
    matched_s, matched_n = sem[ii], native[jj]
    labels = vertices["label"][si[ii]]
    delta = matched_s - matched_n
    dz = delta[:, 2]
    distance = np.linalg.norm(delta, axis=1)
    n_to_s = cKDTree(sem).query(native)[0]
    s_to_n = cKDTree(native).query(sem)[0]
    report = dict(inputs={k: str(getattr(args, k).resolve()) for k in ("semantic", "native", "calib")},
                  native_to_camera_Tcl_0=transform.tolist(), z_limits_m=[args.z_min, args.z_max],
                  projection="cropped pinhole, nearest integer pixel, minimum Z per pixel",
                  image_hw=[cam["image_height"], cam["image_width"]],
                  semantic=sc, native=nc, shared_pixels=len(pixels),
                  native_match_fraction=len(pixels)/len(native),
                  semantic_match_fraction=len(pixels)/len(sem),
                  same_pixel_semantic_minus_native_z=statistics(dz),
                  same_pixel_xyz_distance=statistics(distance),
                  native_to_semantic_nn=statistics(n_to_s), semantic_to_native_nn=statistics(s_to_n),
                  dz_by_semantic_label={str(k): statistics(dz[labels == k]) for k in np.unique(labels)})
    edges = sorted({args.z_min, args.z_max, *(x for x in (2, 5, 10, 20) if args.z_min < x < args.z_max)})
    report["dz_by_native_depth"] = []
    for lo, hi in zip(edges, edges[1:]):
        z = matched_n[:, 2]
        use = (z >= lo) & ((z <= hi) if hi == args.z_max else (z < hi))
        report["dz_by_native_depth"].append(dict(lo_m=lo, hi_m=hi, **statistics(dz[use])))
    out = args.out_dir or args.native.with_name(args.native.stem + "_comparison")
    out.mkdir(parents=True, exist_ok=True)
    w, h = cam["image_width"], cam["image_height"]
    np.savetxt(out / "matched_pixels.csv",
               np.column_stack([pixels % w, pixels // w, ni[jj], si[ii], labels, matched_n,
                                matched_s, dz, distance]), delimiter=",",
               fmt=["%d"] * 5 + ["%.8f"] * 8, comments="",
               header="u,v,native_vertex,semantic_vertex,label,native_x_m,native_y_m,native_z_m,"
                      "semantic_x_m,semantic_y_m,semantic_z_m,dz_m,distance_m")
    plot(out / "comparison.png", sem, native, pixels, dz, n_to_s, s_to_n, w, h)
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(pixels)} shared pixels; depth MAE {np.mean(np.abs(dz)):.4f} m; results: {out}")


if __name__ == "__main__":
    main()
