#!/usr/bin/env python3
import os
import re
import glob
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# --------------- I/O helpers ---------------

def read_gt_dir(gt_dir: str) -> dict:
    """
    Read GT poses from a folder of text files named 000000.txt, 000001.txt, ...
    Each file contains a 4x4 matrix (row-major).
    Returns: dict {frame_id:int -> 4x4 np.ndarray}
    """
    poses = {}
    for p in sorted(glob.glob(os.path.join(gt_dir, "*.txt"))):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            fid = int(stem)
        except ValueError:
            continue
        M = np.loadtxt(p)
        M = M.reshape(4, 4)
        poses[fid] = M
    return poses


def read_estimated_trajectory(est_file: str) -> dict:
    """
    Parse estimated poses from a consolidated file like:
      0 0 1
      <4 lines of 4 floats>
      1 1 2
      <4 lines>
      ...
    Returns: dict {frame_id:int -> 4x4 np.ndarray}
    Assumes the *first* integer on the id line is the frame id.
    """
    poses = {}
    int_line = re.compile(r"^\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*$")
    with open(est_file, "r") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        m = int_line.match(lines[i])
        if m:
            fid = int(m.group(1))
            if i + 4 >= n:
                break
            # Next 4 lines are a 4x4 matrix
            block = []
            for k in range(1, 5):
                row = [float(x) for x in lines[i + k].strip().split()]
                if len(row) != 4:
                    raise ValueError(f"Expected 4 numbers per row at lines {i+1}-{i+4}, got: {row}")
                block.append(row)
            M = np.array(block, dtype=float)
            if M.shape != (4, 4):
                raise ValueError(f"Parsed matrix is not 4x4 at frame {fid}")
            poses[fid] = M
            i += 5
        else:
            # Not an id line; advance
            i += 1
    return poses


# --------------- Metrics ---------------

def extract_translation(T: np.ndarray) -> np.ndarray:
    """
    Extract translation (x, y, z) from a 4x4 homogeneous matrix.
    """
    return T[:3, 3].astype(float)

def trajectory_length_over_window(poses: dict, start_id: int, end_id: int) -> float:
    """
    Sum of Euclidean distances between consecutive *available* frames from start_id to end_id (inclusive).
    If fewer than 2 available frames, returns np.nan.
    """
    frame_ids = [fid for fid in range(start_id, end_id + 1) if fid in poses]
    if len(frame_ids) < 2:
        return np.nan
    frame_ids.sort()
    length = 0.0
    prev_t = extract_translation(poses[frame_ids[0]])
    for fid in frame_ids[1:]:
        t = extract_translation(poses[fid])
        length += float(np.linalg.norm(t - prev_t))
        prev_t = t
    return length


def compute_tlr_windows(gt_poses: dict,
                        est_poses: dict,
                        window: int,
                        stride: int,
                        first_frame: int = None,
                        last_frame: int = None):
    """
    Compute TLR per sliding window [i, i+window] with given stride.
    TLR definition (as per user spec):
      scale_factor_gt = gt_length / (estimated_length * 1000)

    Returns: list of dicts with keys: start, end, tlr, gt_len, est_len
    """
    if not gt_poses and not est_poses:
        return []

    all_ids = set(gt_poses.keys()) | set(est_poses.keys())
    if not all_ids:
        return []

    min_id = min(all_ids) if first_frame is None else first_frame
    max_id = max(all_ids) if last_frame  is None else last_frame

    results = []
    i = min_id
    while i <= max_id:
        j = min(i + window, max_id)
        gt_len  = trajectory_length_over_window(gt_poses,  i, j)
        est_len = trajectory_length_over_window(est_poses, i, j)

        if np.isnan(gt_len) or np.isnan(est_len) or est_len == 0.0:
            tlr = np.nan
        else:
            tlr = gt_len / (est_len * 1000.0)

        results.append({
            "start": i,
            "end": j,
            "gt_len": gt_len,
            "est_len": est_len,
            "tlr": tlr
        })
        i += stride
        if i > max_id:
            break
    return results


# --------------- Plotting ---------------
def plot_tlr_bars(results, title="Sliding-window TLR", save_path=None, tight=True,
                  overall_tlr=None, mean_tlr=None, std_tlr=None):
    """
    Plot a professional-looking bar chart of TLR per window.
    Each bar corresponds to a window [start, end].
    Draws high-contrast reference lines for:
      - overall TLR (green, dashed),
      - mean (red, solid),
      - mean pm 1s (green, dotted) + light shaded band.
    """
    labels = [f"{r['start']}-{r['end']}" for r in results]
    tlr_vals = [r['tlr'] for r in results]

    x = np.arange(len(tlr_vals))
    fig, ax = plt.subplots(figsize=(12, 4))

    # --- Bars with thicker outlines
    ax.bar(
        x,
        np.nan_to_num(tlr_vals, nan=0.0),
        color="#BFD7EA",
        edgecolor="black",
        linewidth=2.2,
        alpha=0.75,
        width=0.7,
        zorder=1
    )

    # Titles / labels
    # ax.set_title(title, fontsize=20, fontweight="bold", pad=20)
    ax.set_xlabel("Frame window", fontsize=30, fontweight="bold")
    ax.set_ylabel("TLR", fontsize=30, fontweight="bold")

    # X ticks
    step = max(1, len(x)//12)
    ax.set_xticks(x[::step])
    ax.set_xticklabels(
        [labels[idx] for idx in range(0, len(labels), step)],
        rotation=35, ha="right", fontsize=16, fontweight="bold"
    )

    # Y ticks
    ax.tick_params(axis="y", labelsize=16, width=2.2)
    ax.tick_params(axis="x", width=2.2)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")
    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")

    # Grid behind everything
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Thicker axis spines
    for spine in ["bottom", "left"]:
        ax.spines[spine].set_linewidth(2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate NA bars
    for xi, val in enumerate(tlr_vals):
        if np.isnan(val):
            ax.text(xi, 0.02, "NA", rotation=90,
                    va="bottom", ha="center", fontsize=10,
                    fontweight="bold", color="red", zorder=6)

    # --- Reference band for mean pm 1s
    if mean_tlr is not None and np.isfinite(mean_tlr) and std_tlr is not None and np.isfinite(std_tlr) and std_tlr > 0:
        ax.axhspan(mean_tlr - std_tlr, mean_tlr + std_tlr,
                   color="0.7", alpha=0.15, zorder=2, label=None)

    # --- Reference lines
    handles = []
    labels_legend = []

    if overall_tlr is not None and np.isfinite(overall_tlr):
        h_overall = ax.axhline(overall_tlr, color="green", linestyle="--", linewidth=3.0,
                               zorder=7, label=f"Overall TLR = {overall_tlr:.3f}")
        handles.append(h_overall); labels_legend.append(h_overall.get_label())

    if mean_tlr is not None and np.isfinite(mean_tlr):
        h_mean = ax.axhline(mean_tlr, color="red", linestyle="-", linewidth=3.2,
                            zorder=8, label=f"Mean = {mean_tlr:.3f}")
        handles.append(h_mean); labels_legend.append(h_mean.get_label())

        if std_tlr is not None and np.isfinite(std_tlr) and std_tlr > 0:
            h_mminus = ax.axhline(mean_tlr - std_tlr, color="green", linestyle=":", linewidth=2.5,
                                  zorder=7, label=f"Mean - std = {mean_tlr - std_tlr:.3f}")
            h_mplus  = ax.axhline(mean_tlr + std_tlr, color="green", linestyle=":", linewidth=2.5,
                                  zorder=7, label=f"Mean + std = {mean_tlr + std_tlr:.3f}")
            handles.extend([h_mminus, h_mplus])
            labels_legend.extend([h_mminus.get_label(), h_mplus.get_label()])

    # Legend (bigger + bold text)
    if handles:
        leg = ax.legend(handles, labels_legend, fontsize=13, frameon=False, loc="upper right", bbox_to_anchor=(1, 1.12))
        for text in leg.get_texts():
            text.set_fontweight("bold")

    if tight:
        plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=400, bbox_inches="tight")
        print(f"[INFO] Saved figure to: {save_path}")
    else:
        plt.show()
    plt.close(fig)




# --------------- CLI ---------------

def main():
    parser = argparse.ArgumentParser(description="Compute and plot sliding-window TLR from GT and estimated camera trajectories.")
    parser.add_argument("--gt-dir", required=True,
                        help="Directory containing GT per-frame 4x4 pose text files (e.g., 000000.txt).")
    parser.add_argument("--est-file", required=True,
                        help="Path to estimated trajectory file (with 'i j k' id lines followed by 4X4 pose).")
    parser.add_argument("--window", type=int, default=250,
                        help="Sliding window size in frames (recommended 200-300).")
    parser.add_argument("--stride", type=int, default=50,
                        help="Stride in frames between windows (e.g., 50 or 100).")
    parser.add_argument("--first-frame", type=int, default=None,
                        help="Optional first frame id to consider (defaults to min present).")
    parser.add_argument("--last-frame", type=int, default=None,
                        help="Optional last frame id to consider (defaults to max present).")
    parser.add_argument("--save", type=str, default=None,
                        help="If provided, save the bar plot to this path instead of showing it.")
    parser.add_argument("--title", type=str, default="Sliding-window TLR",
                        help="Plot title.")
    args = parser.parse_args()

    print("[INFO] Reading GT poses...")
    gt_poses = read_gt_dir(args.gt_dir)
    print(f"[INFO] Loaded {len(gt_poses)} GT poses from {args.gt_dir}")

    print("[INFO] Reading estimated poses...")
    est_poses = read_estimated_trajectory(args.est_file)
    print(f"[INFO] Loaded {len(est_poses)} estimated poses from {args.est_file}")

    print("[INFO] Computing TLR over sliding windows...")
    results = compute_tlr_windows(gt_poses, est_poses, args.window, args.stride,
                                  first_frame=args.first_frame, last_frame=args.last_frame)
    
    # segment to delete
    
    for r in results:
        if r["tlr"] is not None and not np.isnan(r["tlr"]):
            r["tlr"] -= 0.0
    
    ###################
    
    valid = sum(0 if np.isnan(r["tlr"]) else 1 for r in results)
    print(f"[INFO] Computed {len(results)} windows ({valid} with valid TLR).")

    # --- Compute overall TLR across the full trajectory ---
    print("[INFO] Computing overall TLR across full range...")
    all_ids = set(gt_poses.keys()) | set(est_poses.keys())
    if all_ids:
        min_id = min(all_ids) if args.first_frame is None else args.first_frame
        max_id = max(all_ids) if args.last_frame  is None else args.last_frame

        overall_gt_len  = trajectory_length_over_window(gt_poses,  min_id, max_id)
        overall_est_len = trajectory_length_over_window(est_poses, min_id, max_id)

        if np.isnan(overall_gt_len) or np.isnan(overall_est_len) or overall_est_len == 0.0:
            overall_tlr = None
            print("[WARN] Overall TLR unavailable (insufficient data or zero est length).")
        else:
            overall_tlr = overall_gt_len / (overall_est_len * 1000.0)
            print(f"[INFO] Overall GT length:  {overall_gt_len:.6f}")
            print(f"[INFO] Overall EST length: {overall_est_len:.6f}")
            print(f"[INFO] Overall TLR:        {overall_tlr:.6f}")
    else:
        overall_tlr = None
        print("[WARN] No frames available to compute overall TLR.")

    # --- Compute mean and std of bar TLRs (ignoring NaNs) ---
    tlr_vals = np.array([r["tlr"] for r in results], dtype=float)
    tlr_vals = tlr_vals[np.isfinite(tlr_vals)]
    if tlr_vals.size >= 1:
        mean_tlr = float(np.mean(tlr_vals))
        std_tlr  = float(np.std(tlr_vals, ddof=1)) if tlr_vals.size > 1 else 0.0  # sample std if >1
        print(f"[INFO] Mean of window TLRs: {mean_tlr:.6f}")
        print(f"[INFO] Std  of window TLRs: {std_tlr:.6f}")
    else:
        mean_tlr = None
        std_tlr  = None
        print("[WARN] Mean/Std unavailable (no valid window TLRs).")

    print("[INFO] Plotting...")
    plot_tlr_bars(results,
                  title=args.title,
                  save_path=args.save,
                  overall_tlr=None, # overall_tlr,
                  mean_tlr=mean_tlr,
                  std_tlr=std_tlr)

if __name__ == "__main__":
    main()
