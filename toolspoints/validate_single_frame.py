"""Offline ODIN1 obstacle ranging and ground-corridor measurement (metres).

Run without arguments for the bundled test frame. Coordinates on the ground
are right/forward relative to the camera's perpendicular foot on a local plane.
Vehicle forward is assumed parallel to projected camera forward. The grid
measures a lateral cross-section, not a full vehicle swept-volume simulation.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image
from scipy import ndimage

from build_semantic_pointcloud import backproject_pinhole, load_calibration, read_depth_crop


ROOT = Path(__file__).resolve().parents[1]
DX, DS = 0.05, 0.10  # lateral / longitudinal grid cell size, m
GROUND_BAND = 0.12
MIN_HITS = 3


def ground_frame(xyz, labels):
    """Robust fit y = a*x + b*z + c to nearby predicted road points."""
    x, y, z = xyz.T
    road = xyz[(labels == 1) & (z >= 0.7) & (z <= 4) & (np.abs(x) <= 2) & (y > 0)]
    road = road[::max(1, len(road) // 20000)]
    if len(road) < 100:
        return None
    design = np.column_stack((road[:, 0], road[:, 2], np.ones(len(road))))
    good = np.ones(len(road), dtype=bool)
    for _ in range(5):
        coef, _, rank, _ = np.linalg.lstsq(design[good], road[good, 1], rcond=None)
        if rank < 3:
            return None
        residual = road[:, 1] - design @ coef
        mad = np.median(np.abs(residual - np.median(residual)))
        good = np.abs(residual) <= max(.025, 3 * 1.4826 * mad)
        if good.sum() < max(100, .55 * len(road)):
            return None
    if np.ptp(road[good, 0]) < .5 or np.ptp(road[good, 2]) < 1:
        return None
    a, b, c = coef
    up = np.array([a, -1., b])
    height = c / np.linalg.norm(up)
    if height <= 0 or np.hypot(a, b) > .5:
        return None
    up /= np.linalg.norm(up)
    right = np.cross([0., 0., 1.], up)
    right /= np.linalg.norm(right)
    forward = np.cross(up, right)
    ground = xyz @ np.column_stack((right, forward, up))
    ground[:, 2] += height
    info = dict(camera_height_m=height, up_camera=up.tolist(), sampled_points=len(road),
                fit_inliers=int(good.sum()), inlier_vertical_rmse_m=np.sqrt(np.mean(residual[good]**2)))
    return ground, info


def obstacle_measure(xyz, ground, labels, args):
    """Group supported occupied 10 cm voxels in 3D inside the straight-ahead strip."""
    x, s, h = ground.T
    half = args.vehicle_width/2 + args.margin
    select = ((np.abs(x - args.center) <= half) & (s >= args.near) & (s < args.far)
              & (h > GROUND_BAND) & (h <= args.clearance_height) & (labels == 0))
    idx = np.flatnonzero(select)
    if not len(idx):
        return None
    vox = np.floor((ground[idx] - [args.center-half, args.near, 0]) / .10).astype(int)
    shape = tuple(vox.max(axis=0) + 1)
    flat = np.ravel_multi_index(vox.T, shape)
    hits = np.bincount(flat, minlength=np.prod(shape)).reshape(shape)
    groups, _ = ndimage.label(hits >= MIN_HITS, np.ones((3, 3, 3)))
    point_group = groups.ravel()[flat]
    candidates = []
    for group in np.unique(point_group[point_group > 0]):
        take = idx[point_group == group]
        if len(take) < 30 or len(np.unique(flat[point_group == group])) < 3:
            continue
        ranges = np.linalg.norm(xyz[take], axis=1)
        distance = np.percentile(ranges, 5)
        k = take[np.argmin(np.abs(ranges - distance))]
        candidates.append(dict(status="detected", surface_distance_m=distance,
                               forward_at_surface_m=ground[k, 1], surface_xyz_m=xyz[k].tolist(),
                               support_pixels=len(take), method="component_p05_euclidean"))
    return min(candidates, key=lambda c: c["surface_distance_m"], default=None)


def make_grid(ground, labels, args):
    x, s, h = ground.T
    nx = round(2*args.half_span / DX)
    ns = round((args.far-args.near) / DS)
    col = np.floor((x+args.half_span)/DX).astype(int)
    row = np.floor((s-args.near)/DS).astype(int)
    inside = (col >= 0) & (row >= 0) & (col < nx) & (row < ns)
    cell = row[inside]*nx + col[inside]
    h, labels = h[inside], labels[inside]

    def counts(mask):
        return np.bincount(cell[mask], minlength=nx*ns).reshape(ns, nx)

    free = counts((labels == 1) & (np.abs(h) <= GROUND_BAND))
    # Depth-supported non-traversable terrain also bounds the measured width.
    blocked = counts((labels == 0) & (h >= -GROUND_BAND) & (h <= args.clearance_height))
    grid = np.zeros((ns, nx), dtype=np.uint8)
    grid[free >= MIN_HITS] = 1
    grid[blocked >= MIN_HITS] = 2
    return grid


def lateral_clearance(mask):
    """Available centred width in units of DX at each half-cell candidate centre."""
    rows, cols = mask.shape
    widths = np.zeros((rows, 2*cols+1), dtype=int)
    for r, free in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, free, False]))
        for left, right in edges.reshape(-1, 2):
            k = np.arange(2*left, 2*right+1)
            widths[r, k] = np.minimum(k-2*left, 2*right-k)
    return widths


def widest_route(mask, entry, slope):
    """Maximise the minimum supported footprint width along a connected path.

    Across each row boundary change centre within one of the two rows.
    Both endpoints of that lateral move must fit in the same free interval.
    """
    widths = lateral_clearance(mask)
    rows, cols = widths.shape
    scores = np.zeros(cols, dtype=int)
    scores[entry] = widths[0, entry]
    parents = np.full((rows, cols), -1, dtype=int)
    step = int(np.floor(slope * DS / (DX/2) + 1e-9))
    for r in range(1, rows):
        new = np.zeros_like(scores)
        for prev in np.flatnonzero(scores):
            for cur in range(max(0, prev-step), min(cols, prev+step+1)):
                lo, hi = sorted((prev, cur))
                # Traverse laterally either before or after crossing the boundary.
                bridge = max(widths[r-1, lo:hi+1].min(), widths[r, lo:hi+1].min())
                value = min(scores[prev], widths[r, cur], bridge)
                if value > new[cur]:
                    new[cur], parents[r, cur] = value, prev
        scores = new
    best = int(scores.max())
    if best == 0:
        return 0., [], None
    # Resolve ties near the initial heading.
    ends = np.flatnonzero(scores == best)
    path = [int(ends[np.argmin(abs(ends-entry))])]
    for r in range(rows-1, 0, -1):
        path.append(int(parents[r, path[-1]]))
    path.reverse()
    narrow = 0
    for r, k in enumerate(path):
        if widths[r, k] == best:
            narrow = r
            break
        if r:
            lo, hi = sorted((path[r-1], k))
            if max(widths[r-1, lo:hi+1].min(), widths[r, lo:hi+1].min()) == best:
                narrow = r if widths[r, lo:hi+1].min() == best else r-1
                break
    return best*DX, path, narrow


def analyse(args):
    depth_path = args.input_dir / f"{args.frame}_center_crop_1280x1088.png"
    mask_path = args.input_dir / f"{args.frame}_pred_id.png"
    cam, K, crop = load_calibration(args.calib)
    depth, valid = read_depth_crop(depth_path, crop)
    with Image.open(mask_path) as im:
        mask = np.asarray(im)
    if (mask.shape != depth.shape or depth.shape != (cam["image_height"], cam["image_width"])
            or not np.isin(mask, [0, 1]).all()):
        raise ValueError("Expected an aligned, cropped 0/1 prediction ID image")
    valid &= (depth >= .2) & (depth <= 30)
    xyz = backproject_pinhole(depth, K)[valid]
    labels = mask[valid]
    needed = args.vehicle_width + 2*args.margin
    report = dict(frame_id=args.frame, depth_file=str(depth_path), mask_file=str(mask_path),
                  calibration=str(args.calib), valid_depth_pixels=len(xyz),
                  config=dict(forward_range_m=[args.near,args.far], lateral_range_m=[-args.half_span,args.half_span],
                              vehicle_width_m=args.vehicle_width, margin_per_side_m=args.margin,
                              entry_center_m=args.center, required_width_m=needed, max_lateral_slope=args.slope,
                              overhead_cutoff_m=args.clearance_height, ground_band_m=GROUND_BAND,
                              lateral_cell_m=DX, forward_cell_m=DS, min_cell_pixels=MIN_HITS))
    ground_result = ground_frame(xyz, labels)
    if ground_result is None:
        report.update(ground=None, obstacle=dict(status="unknown", surface_distance_m=None),
                      corridor=dict(status="unknown", min_width_m=None, reason="ground_fit_failed"))
        return report, None, []
    ground, report["ground"] = ground_result
    grid = make_grid(ground, labels, args)
    entry = round((args.center + args.half_span)/(DX/2))
    low, path, row = widest_route(grid == 1, entry, args.slope)
    high, _, _ = widest_route(grid != 2, entry, args.slope)
    if low + 1e-9 >= needed:
        status, reason = "passable", "observed_route_meets_width"
    elif high + 1e-9 < needed:
        status, reason = "blocked", "insufficient_width_even_if_unknown_free"
    else:
        status, reason = "unknown", "unobserved_cells_could_change_decision"
    report["corridor"] = dict(status=status, reason=reason,
                              min_width_m=low if status != "unknown" and path else None,
                              observed_route_width_m=low, optimistic_width_m=high,
                              observed_bottleneck_forward_m=None if row is None else args.near+(row+.5)*DS,
                              free_cells=int((grid == 1).sum()), blocked_cells=int((grid == 2).sum()),
                              unknown_cells=int((grid == 0).sum()))
    obstacle = obstacle_measure(xyz, ground, labels, args)
    if obstacle is None:
        edges = np.arange(grid.shape[1]+1)*DX-args.half_span
        strip = (edges[1:] > args.center-needed/2) & (edges[:-1] < args.center+needed/2)
        fully_free = np.all(grid[:, strip] == 1)
        obstacle = dict(status="none_detected" if fully_free else "unknown", surface_distance_m=None)
    report["obstacle"] = obstacle
    return report, grid, path


def save_bev(dest, grid, path, report, args):
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.subplots_adjust(left=.12, right=.97, top=.92, bottom=.24)
    colors = ["#c8c8c8", "#8fd3a2", "#a64124"]
    ax.imshow(grid, origin="lower", interpolation="nearest", cmap=ListedColormap(colors),
              vmin=0, vmax=2, extent=[-args.half_span,args.half_span,args.near,args.far])
    needed = report["config"]["required_width_m"]
    ax.axvline(args.center-needed/2, ls=":", color="black", label="Straight detection strip")
    ax.axvline(args.center+needed/2, ls=":", color="black")
    if path:
        ax.plot(np.asarray(path)*(DX/2)-args.half_span,
                args.near+(np.arange(len(path))+.5)*DS, color="#00387a", label="Observed route centre")
        ax.axhline(report["corridor"]["observed_bottleneck_forward_m"], ls="--", color="#00387a",
                   label="Bottleneck section")
    handles, _ = ax.get_legend_handles_labels()
    handles.extend(Patch(color=c, label=name) for c, name in zip(colors, ["Unknown","Traversable","Blocked"]))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.01), ncol=3, fontsize=8)
    ax.set(xlabel="Right of camera (m)", ylabel="Forward on ground (m)",
           title=f"{args.frame}  |  corridor: {report['corridor']['status']}")
    fig.savefig(dest, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT/"results/testing")
    parser.add_argument("--frame", default="810693527685")
    parser.add_argument("--calib", type=Path, default=ROOT/"segdataodin/calib_1280x1088.yaml")
    parser.add_argument("--out-dir", type=Path)
    for name, value in dict(near=1., far=5., half_span=3., vehicle_width=1.6, margin=.2,
                            center=0., slope=.5, clearance_height=2.5).items():
        parser.add_argument("--"+name.replace("_","-"), type=float, default=value)
    args = parser.parse_args()
    if not (0 <= args.near < args.far and args.vehicle_width > 0 and args.margin >= 0
            and args.slope >= 0 and args.clearance_height > GROUND_BAND
            and abs(args.center)+args.vehicle_width/2+args.margin <= args.half_span):
        parser.error("Check ground range, vehicle dimensions, centre and height")
    for units in ((args.far-args.near)/DS, 2*args.half_span/DX, (args.center+args.half_span)/(DX/2)):
        if not np.isclose(units, round(units), atol=1e-8, rtol=0):
            parser.error("Align bounds and entry centre to the sampling grid")
    report, grid, path = analyse(args)
    out = args.out_dir or args.input_dir / (args.frame+"_offline")
    out.mkdir(parents=True, exist_ok=True)
    if grid is not None:
        save_bev(out/"bev.png", grid, path, report, args)
        report["bev_file"] = "bev.png"
    else:
        report["bev_file"] = None
    result = json.dumps(report, indent=2, allow_nan=False)
    (out/"result.json").write_text(result+"\n", encoding="utf-8")
    print(result)
    print(out)


if __name__ == "__main__":
    main()
