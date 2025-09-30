#!/usr/bin/env python3
import argparse
import os
import sys
from typing import Tuple, Optional, List, Dict

import numpy as np
import open3d as o3d
from PIL import Image


def load_intrinsics(path: str) -> Tuple[float, float, float, float]:
    """
    Load intrinsics from file.
    Supports:
      - .npy with 3x3 or 4x4 (K in top-left 3x3)
      - text with 3x3 values (9 numbers)
      - text with fx fy cx cy (4 numbers)
      - text with 4x4 values (16 numbers, K in top-left 3x3)
    Returns: fx, fy, cx, cy
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        K = np.load(path)
        if K.shape == (3, 3):
            return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        elif K.shape == (4, 4):
            return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        else:
            raise ValueError(f"Unsupported intrinsics shape {K.shape}")

    vals = []
    with open(path, "r") as f:
        for line in f:
            parts = [p for p in line.replace(",", " ").split() if p]
            vals.extend(parts)
    vals = [float(x) for x in vals]

    if len(vals) == 4:   # fx fy cx cy
        return vals[0], vals[1], vals[2], vals[3]
    if len(vals) == 9:   # 3x3
        K = np.array(vals).reshape(3, 3)
        return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if len(vals) == 16:  # 4x4
        M = np.array(vals).reshape(4, 4)
        return float(M[0, 0]), float(M[1, 1]), float(M[0, 2]), float(M[1, 2])

    raise ValueError(
        f"Unsupported intrinsics format in {path} (got {len(vals)} numbers). "
        "Provide .npy (3x3 or 4x4) or text with 3x3/4x4 matrix or 'fx fy cx cy'."
    )


def load_rgb_image(rgb_path: str) -> np.ndarray:
    """Load an RGB image and return float array in [0,1], shape (H, W, 3), RGB."""
    img = Image.open(rgb_path).convert("RGB")
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def load_mask(path: str, shape: Tuple[int, int]) -> np.ndarray:
    """
    Load a GT subset mask (npy or image). Returns boolean mask with given target shape.
    Non-zero = valid.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        m = np.load(path)
    else:
        m = Image.open(path)
        m = np.asarray(m)
    if m.ndim == 3:  # squeeze color channels if any
        m = m[..., 0]
    if m.shape != shape:
        raise ValueError(f"--gt-mask shape {m.shape} != expected disparity shape {shape}")
    return m != 0


def disparity_to_points_and_mask(
    disp: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    baseline: float,
    min_disp: float = 1e-6,
    max_depth: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert disparity to 3D points and return (pts[N,3], u[N], v[N], z[N]).
    u,v are integer pixel coordinates of the valid points (for color sampling).
    """
    if disp.ndim != 2:
        raise ValueError(f"disp must be 2D, got shape {disp.shape}")

    H, W = disp.shape
    mask = disp > min_disp
    depth = (fx * baseline) / (disp + 1e-12)
    if max_depth is not None:
        mask &= (depth <= max_depth)
    if not np.any(mask):
        raise ValueError("No valid points after masking.")

    u, v = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
    u_valid = u[mask]
    v_valid = v[mask]
    z = depth[mask]

    x = (u_valid - cx) * z / fx
    y = (v_valid - cy) * z / fy
    pts = np.stack([x, y, z], axis=1)
    return pts, u_valid, v_valid, z


def make_pcd(points: np.ndarray, color: Tuple[float, float, float] = None,
             colors_array: np.ndarray = None,
             voxel_size: Optional[float] = None) -> o3d.geometry.PointCloud:
    """Create an Open3D point cloud with single color or per-point colors."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors_array is not None:
        if colors_array.shape[0] != points.shape[0]:
            raise ValueError("colors_array length must match number of points")
        pcd.colors = o3d.utility.Vector3dVector(colors_array.astype(np.float64))
    elif color is not None:
        pcd.colors = o3d.utility.Vector3dVector(
            np.tile(np.asarray(color, dtype=float).reshape(1, 3), (points.shape[0], 1))
        )
    else:
        pcd.colors = o3d.utility.Vector3dVector(
            np.tile(np.array([0.5, 0.5, 0.5]), (points.shape[0], 1))
        )
    if voxel_size and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size=float(voxel_size))
    return pcd


def compute_nn_dists(pcd_src: o3d.geometry.PointCloud,
                     pcd_tgt: o3d.geometry.PointCloud) -> np.ndarray:
    """For each point in src, distance to its nearest neighbor in tgt."""
    return np.asarray(pcd_src.compute_point_cloud_distance(pcd_tgt), dtype=np.float64)


def chamfer_distance(pcd_a, pcd_b) -> float:
    """Symmetric Chamfer (mean of NN distances, not squared)."""
    d_ab = compute_nn_dists(pcd_a, pcd_b)
    d_ba = compute_nn_dists(pcd_b, pcd_a)
    return 0.5 * (d_ab.mean() + d_ba.mean())


def hausdorff_percentile(pcd_a, pcd_b, pct: float = 95.0) -> float:
    """Symmetric Hausdorff at given percentile; take max of two directions."""
    d_ab = compute_nn_dists(pcd_a, pcd_b)
    d_ba = compute_nn_dists(pcd_b, pcd_a)
    return float(max(np.percentile(d_ab, pct), np.percentile(d_ba, pct)))


def precision_recall_fscore(pcd_est, pcd_gt, thresholds: List[float]):
    """
    Return list of (threshold, precision, recall, F1).
    Precision: EST->GT within threshold.
    Recall:    GT->EST within threshold.
    """
    d_est_to_gt = compute_nn_dists(pcd_est, pcd_gt)
    d_gt_to_est = compute_nn_dists(pcd_gt, pcd_est)
    out = []
    for t in thresholds:
        P = float((d_est_to_gt <= t).mean()) if d_est_to_gt.size else 0.0
        R = float((d_gt_to_est <= t).mean()) if d_gt_to_est.size else 0.0
        F1 = (2 * P * R / (P + R)) if (P + R) > 0 else 0.0
        out.append((t, P, R, F1))
    return out


def depth_metrics(depth_est: np.ndarray, depth_gt: np.ndarray, mask: np.ndarray):
    """
    Standard monocular depth metrics on overlapping GT subset:
      - RMSE (linear)
      - AbsRel
      - SqRel
      - d-accuracies: d<1.25, d<1.25^2, d<1.25^3
    Returns dict and valid count.
    """
    m = mask & np.isfinite(depth_est) & np.isfinite(depth_gt) & (depth_est > 0) & (depth_gt > 0)
    n = int(m.sum())
    if n == 0:
        return {"RMSE": np.nan, "AbsRel": np.nan, "SqRel": np.nan, "d1": np.nan, "d2": np.nan, "d3": np.nan}, 0

    z_e = depth_est[m]
    z_g = depth_gt[m]

    rmse = np.sqrt(np.mean((z_e - z_g) ** 2))
    absrel = float(np.mean(np.abs(z_e - z_g) / z_g))
    sqrel = float(np.mean(((z_e - z_g) ** 2) / z_g))

    ratio = np.maximum(z_e / z_g, z_g / z_e)
    d1 = float((ratio < 1.25).mean())
    d2 = float((ratio < 1.25**2).mean())
    d3 = float((ratio < 1.25**3).mean())

    return {"RMSE": float(rmse), "AbsRel": absrel, "SqRel": sqrel, "d1": d1, "d2": d2, "d3": d3}, n


def build_argparser():
    p = argparse.ArgumentParser(
        description="Visualize GT/EST point clouds, and compute depth + 3D metrics. Supports single pair or batch folders."
    )
    # Single-pair
    p.add_argument("--gt", help="Path to ground-truth disparity .npy (single-pair mode)")
    p.add_argument("--est", help="Path to estimated disparity .npy (single-pair mode)")

    # Batch mode
    p.add_argument("--gt-dir", help="Directory containing GT disparity .npy files (batch mode)")
    p.add_argument("--est-dir", help="Directory containing EST disparity .npy files (batch mode)")

    p.add_argument("--intrinsics", required=True,
                   help="Path to intrinsics (.npy 3x3/4x4 or text with 3x3/4x4 or 'fx fy cx cy').")
    p.add_argument("--baseline", type=float, required=True,
                   help="Stereo baseline (units define output units; meters recommended).")
    p.add_argument("--min-disp", type=float, default=1e-6, help="Minimum valid disparity.")
    p.add_argument("--max-depth", type=float, default=None,
                   help="Optional max depth clamp (same units as baseline).")
    p.add_argument("--gt-mask", type=str, default=None,
                   help="Optional GT subset mask (npy or image). Nonzero=valid region for depth metrics (single or same for all frames).")

    p.add_argument("--voxel-size", type=float, default=None,
                   help="Voxel downsample size for point clouds (same units as baseline).")

    # RGB for textured view (single visualization)
    p.add_argument("--rgb", type=str, default=None, help="Single RGB image for colorizing points.")
    p.add_argument("--rgb-dir", type=str, default=None, help="Directory containing RGB images.")
    p.add_argument("--rgb-name", type=str, default="000000.png",
                   help="File name inside --rgb-dir (default: 000000.png).")

    # F-score thresholds (default 1 mm and 2 mm if baseline in meters)
    p.add_argument("--fscore-thrs", type=str, default="0.001,0.002",
                   help="Comma-separated 3D distance thresholds for F-score (same units as baseline).")

    # Output
    p.add_argument("--csv-out", type=str, default=None,
                   help="Optional path to save per-pair metrics as CSV (batch mode).")

    p.add_argument("--no-view", action="store_true", help="Skip Open3D viewers.")
    p.add_argument("--disp-scale", type=float, default=1000.0,
               help="Divide loaded disparities by this factor (e.g., 1000 if stored in milli-pixels).")
    return p


def parse_thresholds(thr_str: str) -> List[float]:
    vals = []
    for token in thr_str.split(","):
        token = token.strip()
        if token:
            vals.append(float(token))
    return vals if vals else [0.001, 0.002]


def resolve_rgb_path(args) -> Optional[str]:
    if args.rgb:
        if not os.path.isfile(args.rgb):
            raise FileNotFoundError(f"--rgb file not found: {args.rgb}")
        return args.rgb
    if args.rgb_dir:
        candidate = os.path.join(args.rgb_dir, args.rgb_name)
        if not os.path.isfile(candidate):
            raise FileNotFoundError(f"RGB image not found at {candidate} (change with --rgb-name)")
        return candidate
    return None


def compute_all_metrics_for_pair(
    gt_disp: np.ndarray,
    est_disp: np.ndarray,
    fx: float, fy: float, cx: float, cy: float,
    baseline: float,
    min_disp: float,
    max_depth: Optional[float],
    voxel_size: Optional[float],
    fscore_thrs: List[float],
    gt_mask_global: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute depth metrics + 3D metrics for one GT/EST disparity pair."""
    # Depth maps
    depth_gt_full = (fx * baseline) / (gt_disp + 1e-12)
    depth_est_full = (fx * baseline) / (est_disp + 1e-12)

    H, W = gt_disp.shape
    if gt_mask_global is None:
        gt_subset = np.ones((H, W), dtype=bool)
    else:
        if gt_mask_global.shape != (H, W):
            raise ValueError(f"GT mask shape {gt_mask_global.shape} != disparity shape {(H, W)}")
        gt_subset = gt_mask_global

    valid_overlap = (gt_disp > min_disp) & (est_disp > min_disp) & gt_subset
    if max_depth is not None:
        valid_overlap &= (depth_gt_full <= max_depth) & (depth_est_full <= max_depth)

    # Depth metrics
    dmetrics, n_valid = depth_metrics(depth_est_full, depth_gt_full, valid_overlap)

    # 3D point clouds for 3D metrics
    pts_gt, _, _, _ = disparity_to_points_and_mask(
        gt_disp, fx, fy, cx, cy, baseline, min_disp, max_depth
    )
    pts_est, _, _, _ = disparity_to_points_and_mask(
        est_disp, fx, fy, cx, cy, baseline, min_disp, max_depth
    )

    pcd_gt = make_pcd(pts_gt, color=(1.0, 0.0, 0.0), voxel_size=voxel_size)
    pcd_est = make_pcd(pts_est, color=(0.0, 1.0, 0.0), voxel_size=voxel_size)

    cd = chamfer_distance(pcd_est, pcd_gt)
    hd95 = hausdorff_percentile(pcd_est, pcd_gt, pct=95.0)
    prf = precision_recall_fscore(pcd_est, pcd_gt, fscore_thrs)

    # Flatten thresholds: store F1 per threshold; also store P/R optionally
    metrics = {
        "N_valid": float(n_valid),
        "RMSE": dmetrics["RMSE"],
        "AbsRel": dmetrics["AbsRel"],
        "SqRel": dmetrics["SqRel"],
        "delta1": dmetrics["d1"],
        "delta2": dmetrics["d2"],
        "delta3": dmetrics["d3"],
        "Chamfer": cd,
        "Hausdorff95": hd95,
    }
    for idx, (t, P, R, F1) in enumerate(prf):
        metrics[f"F1@{t:g}"] = F1
        metrics[f"P@{t:g}"] = P
        metrics[f"R@{t:g}"] = R

    return metrics


def print_single_pair_report(name: str, metrics: Dict[str, float], fscore_thrs: List[float]):
    print(f"\n--- Metrics for {name} ---")
    print(f"N valid pixels: {int(metrics['N_valid'])}")
    print(f"RMSE (depth):   {metrics['RMSE']:.6f} (units of baseline)")
    print(f"AbsRel:         {metrics['AbsRel']:.6f}")
    print(f"SqRel:          {metrics['SqRel']:.6f}")
    print(f"d<1.25:         {metrics['delta1']*100:.2f}%")
    print(f"d<1.25^2:        {metrics['delta2']*100:.2f}%")
    print(f"d<1.25^3:        {metrics['delta3']*100:.2f}%")
    print(f"Chamfer (mean): {metrics['Chamfer']:.6f}")
    print(f"Hausdorff-95%:  {metrics['Hausdorff95']:.6f}")
    for t in fscore_thrs:
        print(f"F1 @ {t:g}:     {metrics[f'F1@{t:g}']*100:.2f}%  "
              f"(P={metrics[f'P@{t:g}']*100:.2f}%, R={metrics[f'R@{t:g}']*100:.2f}%)")


def aggregate_and_print(all_results: List[Tuple[str, Dict[str, float]]], fscore_thrs: List[float]):
    # Collect per-metric arrays
    keys = ["RMSE", "AbsRel", "SqRel", "delta1", "delta2", "delta3", "Chamfer", "Hausdorff95"] + \
           [f"F1@{t:g}" for t in fscore_thrs]

    agg = {}
    for k in keys:
        arr = np.array([res[k] for _, res in all_results], dtype=float)
        agg[k] = {
            "mean": float(np.nanmean(arr)),
            "median": float(np.nanmedian(arr)),
            "var": float(np.nanvar(arr)),
            "max": float(np.nanmax(arr)),
            "max_file": all_results[int(np.nanargmax(arr))][0],
        }

    print("\n=== Aggregate over all pairs ===")
    for k in keys:
        a = agg[k]
        print(f"{k:12s}  mean={a['mean']:.6f}  median={a['median']:.6f}  var={a['var']:.6f}  "
              f"max={a['max']:.6f} (at {a['max_file']})")
    print("================================")

    # First / last frame drift (by filename order)
    first_name, first_metrics = all_results[0]
    last_name, last_metrics = all_results[-1]
    print(f"\n=== First vs Last frame ===")
    print_single_pair_report(f"FIRST ({first_name})", first_metrics, fscore_thrs)
    print_single_pair_report(f"LAST  ({last_name})", last_metrics, fscore_thrs)

    print("\n--- Drift (Last - First) ---")
    for k in keys:
        dv = last_metrics[k] - first_metrics[k]
        if k.startswith("delta") or k.startswith("F1@"):
            # percentages for readability
            print(f"{k:12s}: {dv*100:.2f} %-points")
        else:
            print(f"{k:12s}: {dv:.6f}")
    print("----------------------------\n")

    return agg


def save_csv(all_results: List[Tuple[str, Dict[str, float]]], fscore_thrs: List[float], path: str):
    # Build header
    cols = ["file", "N_valid", "RMSE", "AbsRel", "SqRel", "delta1", "delta2", "delta3", "Chamfer", "Hausdorff95"]
    for t in fscore_thrs:
        cols += [f"F1@{t:g}", f"P@{t:g}", f"R@{t:g}"]

    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for name, m in all_results:
            row = [name, int(m["N_valid"]), m["RMSE"], m["AbsRel"], m["SqRel"],
                   m["delta1"], m["delta2"], m["delta3"], m["Chamfer"], m["Hausdorff95"]]
            for t in fscore_thrs:
                row += [m[f"F1@{t:g}"], m[f"P@{t:g}"], m[f"R@{t:g}"]]
            w.writerow(row)
    print(f"Saved CSV: {path}")


def main():
    args = build_argparser().parse_args()
    fscore_thrs = parse_thresholds(args.fscore_thrs)

    # Mode check
    batch_mode = (args.gt_dir is not None) and (args.est_dir is not None)
    single_mode = (args.gt is not None) and (args.est is not None)
    if not batch_mode and not single_mode:
        print("Provide either --gt & --est (single) OR --gt-dir & --est-dir (batch).", file=sys.stderr)
        sys.exit(1)

    # Intrinsics
    try:
        fx, fy, cx, cy = load_intrinsics(args.intrinsics)
    except Exception as e:
        print(f"Error loading intrinsics: {e}", file=sys.stderr)
        sys.exit(1)

    gt_mask_global = None
    if args.gt_mask:
        # If used in batch, this same mask is applied to all frames
        # (fits common GT-valid subset practice)
        # We'll validate shape at first pair.
        gt_mask_global = np.load(args.gt_mask) if args.gt_mask.endswith(".npy") else np.asarray(Image.open(args.gt_mask))
        if gt_mask_global.ndim == 3:
            gt_mask_global = gt_mask_global[..., 0]
        gt_mask_global = gt_mask_global != 0

    if single_mode:
        # ----- Single pair path (kept as before) -----
        try:
            gt_disp = np.load(args.gt) / args.disp_scale
            est_disp = np.load(args.est) / args.disp_scale
        except Exception as e:
            print(f"Error loading disparity .npy files: {e}", file=sys.stderr)
            sys.exit(1)

        if gt_disp.shape != est_disp.shape:
            print(f"[WARN] GT and EST disparity shapes differ: {gt_disp.shape} vs {est_disp.shape}", file=sys.stderr)

        metrics = compute_all_metrics_for_pair(
            gt_disp, est_disp, fx, fy, cx, cy, args.baseline,
            args.min_disp, args.max_depth, args.voxel_size, fscore_thrs, gt_mask_global
        )
        print_single_pair_report(os.path.basename(args.gt), metrics, fscore_thrs)

        # Build pcds for optional visualization & texture (reuse work inside compute if needed)
        pts_gt, u_gt, v_gt, _ = disparity_to_points_and_mask(
            gt_disp, fx, fy, cx, cy, args.baseline, args.min_disp, args.max_depth
        )
        pts_est, u_est, v_est, _ = disparity_to_points_and_mask(
            est_disp, fx, fy, cx, cy, args.baseline, args.min_disp, args.max_depth
        )
        pcd_gt = make_pcd(pts_gt, color=(1.0, 0.0, 0.0), voxel_size=args.voxel_size)
        pcd_est = make_pcd(pts_est, color=(0.0, 1.0, 0.0), voxel_size=args.voxel_size)

        if not args.no_view:
            print("Showing red/green overlay... (close this window to continue)")
            o3d.visualization.draw_geometries([pcd_gt, pcd_est])

        rgb_path = resolve_rgb_path(args)
        if rgb_path is not None:
            rgb = load_rgb_image(rgb_path)
            H_img, W_img, _ = rgb.shape
            u_gt_c = np.clip(u_gt, 0, W_img - 1); v_gt_c = np.clip(v_gt, 0, H_img - 1)
            u_est_c = np.clip(u_est, 0, W_img - 1); v_est_c = np.clip(v_est, 0, H_img - 1)
            colors_gt = rgb[v_gt_c, u_gt_c, :]
            colors_est = rgb[v_est_c, u_est_c, :]
            pcd_gt_tex = make_pcd(pts_gt, colors_array=colors_gt, voxel_size=args.voxel_size)
            pcd_est_tex = make_pcd(pts_est, colors_array=colors_est, voxel_size=args.voxel_size)

            if not args.no_view:
                print(f"Showing textured point clouds using RGB: {rgb_path}")
                o3d.visualization.draw_geometries([pcd_gt_tex, pcd_est_tex])
        return

    # ----- Batch path -----
    gt_files = sorted([f for f in os.listdir(args.gt_dir) if f.lower().endswith(".npy")])
    est_files_set = set([f for f in os.listdir(args.est_dir) if f.lower().endswith(".npy")])

    matched = [f for f in gt_files if f in est_files_set]
    if not matched:
        print("No matching .npy filenames between GT and EST directories.", file=sys.stderr)
        sys.exit(1)

    all_results: List[Tuple[str, Dict[str, float]]] = []

    for fname in matched:
        gt_path = os.path.join(args.gt_dir, fname)
        est_path = os.path.join(args.est_dir, fname)
        try:
            gt_disp = np.load(gt_path) / args.disp_scale
            est_disp = np.load(est_path) / args.disp_scale
        except Exception as e:
            print(f"[SKIP] Failed to load {fname}: {e}", file=sys.stderr)
            continue

        if gt_disp.shape != est_disp.shape:
            print(f"[SKIP] Shape mismatch for {fname}: {gt_disp.shape} vs {est_disp.shape}", file=sys.stderr)
            continue

        # Validate/adjust GT mask once if needed
        if (gt_mask_global is not None) and (gt_mask_global.shape != gt_disp.shape):
            print(f"[ERROR] --gt-mask shape {gt_mask_global.shape} != disparity shape {gt_disp.shape} for {fname}.", file=sys.stderr)
            sys.exit(1)

        metrics = compute_all_metrics_for_pair(
            gt_disp, est_disp, fx, fy, cx, cy, args.baseline,
            args.min_disp, args.max_depth, args.voxel_size, fscore_thrs, gt_mask_global
        )
        all_results.append((fname, metrics))

    if not all_results:
        print("No valid pairs evaluated.", file=sys.stderr)
        sys.exit(1)

    # Aggregate + drift
    aggregate_and_print(all_results, fscore_thrs)

    # Optional CSV
    if args.csv_out:
        save_csv(all_results, fscore_thrs, args.csv_out)

    # Optional quick visualization for the FIRST pair (just to keep feature parity)
    if not args.no_view:
        first_name = all_results[0][0]
        gt_path = os.path.join(args.gt_dir, first_name)
        est_path = os.path.join(args.est_dir, first_name)
        gt_disp = np.load(gt_path) / args.disp_scale
        est_disp = np.load(est_path) / args.disp_scale
        pts_gt, _, _, _ = disparity_to_points_and_mask(
            gt_disp, fx, fy, cx, cy, args.baseline, args.min_disp, args.max_depth
        )
        pts_est, _, _, _ = disparity_to_points_and_mask(
            est_disp, fx, fy, cx, cy, args.baseline, args.min_disp, args.max_depth
        )
        pcd_gt = make_pcd(pts_gt, color=(1.0, 0.0, 0.0), voxel_size=args.voxel_size)
        pcd_est = make_pcd(pts_est, color=(0.0, 1.0, 0.0), voxel_size=args.voxel_size)
        print(f"Showing red/green overlay for first matched pair: {first_name}")
        o3d.visualization.draw_geometries([pcd_gt, pcd_est])


if __name__ == "__main__":
    main()
