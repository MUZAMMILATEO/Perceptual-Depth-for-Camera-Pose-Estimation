#!/usr/bin/env python3
import argparse
import json
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import cm

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)
from matplotlib.ticker import FormatStrFormatter

def normalize_points(P):
    """Normalize Nx3 array to [0,1] range per axis."""
    P = np.asarray(P)
    mins = P.min(axis=0)
    maxs = P.max(axis=0)
    rng = np.where(maxs - mins > 1e-9, maxs - mins, 1.0)  # avoid div by zero
    Pn = (P - mins) / rng
    return Pn

def traj_centers(T_list):
    """Return Nx3 array of camera centres (translations) from list of 4x4 Twc/Tcw."""
    if not T_list:
        return np.zeros((0,3))
    return np.stack([T[:3,3] for T in T_list], axis=0)

def set_axes_equal_3d(ax, nticks=3):
    """Equal aspect for 3D; bold axis styling; ticks not at the ends."""
    xs = ax.get_xlim3d(); ys = ax.get_ylim3d(); zs = ax.get_zlim3d()
    xmid = 0.5*(xs[0]+xs[1]); ymid = 0.5*(ys[0]+ys[1]); zmid = 0.5*(zs[0]+zs[1])
    max_range = max(xs[1]-xs[0], ys[1]-ys[0], zs[1]-zs[0])
    r = max_range/2.0
    xlim = (xmid-r, xmid+r); ylim = (ymid-r, ymid+r); zlim = (zmid-r, zmid+r)

    ax.set_xlim3d(xlim); ax.set_ylim3d(ylim); ax.set_zlim3d(zlim)

    # Ticks not at the ends to avoid overlap
    def inner_ticks(lim, n):
        if n <= 0:
            return []
        return np.linspace(lim[0], lim[1], n + 2)[1:-1]  # drop endpoints

    ax.set_xticks(inner_ticks(xlim, nticks))
    ax.set_yticks(inner_ticks(ylim, nticks))
    ax.set_zticks(inner_ticks(zlim, nticks))

    # Cleaner numeric labels
    fmt = FormatStrFormatter('%.3g')
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.zaxis.set_major_formatter(fmt)

    # Bold tick labels + thicker ticks
    ax.tick_params(axis='both', which='major', labelsize=10, width=1.6, length=6)
    ax.tick_params(axis='both', which='minor', width=1.2, length=4)

def plot_two_trajs_3d(Pf, Pb, title="3D trajectories", labels=("forward","backward"), nticks=4):
    # Normalize both sets independently but with same scaling
    P_all = np.vstack([Pf, Pb])
    mins, maxs = P_all.min(axis=0), P_all.max(axis=0)
    rng = np.where(maxs - mins > 1e-9, maxs - mins, 1.0)
    Pf = (Pf - mins) / rng
    Pb = (Pb - mins) / rng

    fig = plt.figure(figsize=(8,7))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(Pf[:,0], Pf[:,1], Pf[:,2], '-', lw=2, color='#1f77b4', label=labels[0])
    ax.plot(Pb[:,0], Pb[:,1], Pb[:,2], '-', lw=2, color='#d62728', label=labels[1])

    ax.scatter(Pf[0,0], Pf[0,1], Pf[0,2], c='#1f77b4', s=40, marker='o')
    ax.scatter(Pf[-1,0], Pf[-1,1], Pf[-1,2], c='#1f77b4', s=60, marker='^')
    ax.scatter(Pb[0,0], Pb[0,1], Pb[0,2], c='#d62728', s=40, marker='o')
    ax.scatter(Pb[-1,0], Pb[-1,1], Pb[-1,2], c='#d62728', s=60, marker='^')

    # Bold labels
    ax.set_xlabel('X', fontweight='bold')
    ax.set_ylabel('Y', fontweight='bold')
    ax.set_zlabel('Z', fontweight='bold')
    ax.set_title(title); ax.legend()

    # Set axes explicitly to [0,1]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)

    # Generate ticks but drop endpoints
    ticks = np.linspace(0, 1, nticks + 2)[1:-1]
    ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_zticks(ticks)

    ax.tick_params(axis='both', which='major', labelsize=9, width=1.6, length=6)
    plt.tight_layout(); plt.show()




# ---------------------- I/O: pose logs ----------------------

def read_poses_log(txt_path):
    """
    Reads poses from a text file with blocks:
      <i> <something> <something>
      4 lines, each with 4 floats (a 4x4 matrix)

    Returns:
      poses: list of (4,4) float64 arrays
      frame_ids: list of int (from first token per header line)
    """
    poses, frame_ids = [], []

    with open(txt_path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip() != ""]

    i = 0
    while i < len(lines):
        header = lines[i].split()
        i += 1
        if len(header) < 1:
            break

        # frame id (first token); fallback to running index
        try:
            fid = int(header[0])
        except ValueError:
            fid = len(poses)

        if i + 3 >= len(lines):
            break

        M = []
        for _ in range(4):
            M.append([float(x) for x in lines[i].split()])
            i += 1
        M = np.array(M, dtype=np.float64)

        if M.shape == (4, 4):
            poses.append(M)
            frame_ids.append(fid)

    # ensure monotonic order by frame id
    order = np.argsort(frame_ids)
    poses = [poses[k] for k in order]
    frame_ids = [frame_ids[k] for k in order]
    return poses, frame_ids


def write_poses_log(txt_path, poses):
    """
    Writes poses as a simple log with:
      i i (i+1)
      4x4 matrix rows
    """
    Path(txt_path).parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w") as f:
        for i, T in enumerate(poses):
            f.write(f"{i} {i} {i+1}\n")
            for r in range(4):
                f.write(" ".join(f"{v:.8f}" for v in T[r]) + "\n")


# ---------------------- Math helpers ----------------------

def invert_T(T):
    """Invert a 4x4 rigid/Sim(3)-like matrix (assuming last row [0 0 0 1])."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def umeyama(A, B, with_scale=True):
    """
    Umeyama alignment that maps B -> A:
      minimize sum || A_i - (s R B_i + t) ||^2
    A, B: (3,N)
    Returns s, R (3x3), t (3,)
    """
    assert A.shape == B.shape and A.shape[0] == 3
    N = A.shape[1]
    mu_A = A.mean(axis=1, keepdims=True)
    mu_B = B.mean(axis=1, keepdims=True)
    X = A - mu_A
    Y = B - mu_B
    C = (Y @ X.T) / N  # covariance B->A

    U, D, Vt = np.linalg.svd(C)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1

    R = U @ S @ Vt
    if with_scale:
        varY = (Y * Y).sum() / N
        s = np.trace(np.diag(D) @ S) / varY
    else:
        s = 1.0

    t = (mu_A - s * R @ mu_B).reshape(3)
    return s, R, t


def apply_similarity_on_Twc(T, s, Rs, ts):
    """
    T: 4x4 Twc
    Apply Sim(3): R' = Rs R, t' = s Rs t + ts
    """
    R = T[:3, :3]
    t = T[:3, 3]
    Rn = Rs @ R
    tn = s * (Rs @ t) + ts
    Tout = np.eye(4)
    Tout[:3, :3] = Rn
    Tout[:3, 3] = tn
    return Tout


def rot_angle_deg(R):
    """Angle of rotation matrix in degrees."""
    v = (np.trace(R) - 1.0) * 0.5
    v = np.clip(v, -1.0, 1.0)
    return np.degrees(np.arccos(v))
    
def rot_angle_rad(R):
    """Angle of rotation matrix in radians."""
    v = (np.trace(R) - 1.0) * 0.5
    v = np.clip(v, -1.0, 1.0)
    return np.arccos(v) 


# ---------------------- F/B consistency core ----------------------

def fb_consistency(Twc_fwd, Twc_bwd):
    """
    Twc_fwd, Twc_bwd: lists of 4x4 Twc for frames 0..N-1.
    Twc_bwd must correspond to the SAME frame indices (after any reversing).
    Returns per-frame arrays and summary dict.
    """
    N = min(len(Twc_fwd), len(Twc_bwd))
    Twc_fwd = Twc_fwd[:N]
    Twc_bwd = Twc_bwd[:N]

    # Align using camera centres (Umeyama on translations)
    Pf = np.stack([T[:3, 3] for T in Twc_fwd], axis=1)  # (3,N)
    Pb = np.stack([T[:3, 3] for T in Twc_bwd], axis=1)
    s, Rs, ts = umeyama(Pf, Pb, with_scale=True)

    # Transform backward poses by the similarity
    Twc_b_aligned = [apply_similarity_on_Twc(T, s, Rs, ts) for T in Twc_bwd]

    # Per-frame gaps
    e_t_mm, e_r_rad = [], []
    for k in range(N):
        tf = Twc_fwd[k][:3, 3]
        tb = Twc_b_aligned[k][:3, 3]
        Rf = Twc_fwd[k][:3, :3]
        Rb = Twc_b_aligned[k][:3, :3]

        e_t_mm.append(float(np.linalg.norm(tf - tb) * 1000.0))
        Rgap = Rf @ Rb.T
        e_r_rad.append(float(rot_angle_rad(Rgap)))

    e_t_mm = np.array(e_t_mm)
    e_r_rad = np.array(e_r_rad)

    def stats(x):
        return dict(mean=float(x.mean()),
                    med=float(np.median(x)),
                    p95=float(np.percentile(x, 95)),
                    max=float(x.max()))

    return {
        "per_frame": {"trans_mm": e_t_mm.tolist(), "rot_rad": e_r_rad.tolist()},
        "summary": {"trans_mm": stats(e_t_mm), "rot_rad": stats(e_r_rad)},
        "sim3": {"scale": float(s), "R": Rs.tolist(), "t": ts.tolist()},
        "N": int(N),
    }


# ---------------------- Variants: axis flips & inversion ----------------------

RX_PI = np.diag([1, -1, -1, 1])
RY_PI = np.diag([-1, 1, -1, 1])
RZ_PI = np.diag([-1, -1, 1, 1])

def left_mult_all(poses, M):
    """Left-multiply each Twc by 4x4 M."""
    return [M @ T for T in poses]

def invert_all(poses):
    return [invert_T(T) for T in poses]


# ---------------------- CLI ----------------------

def main():
    ap = argparse.ArgumentParser(description="Forward-Backward consistency of trajectories with axis-flip/inversion trials.")
    ap.add_argument("--fwd", required=True, help="Forward trajectory file (pose log).")
    ap.add_argument("--bwd", required=True, help="Backward trajectory file (pose log).")
    ap.add_argument("--pose_type", choices=["Twc", "Tcw"], default="Twc",
                    help="Type stored in both logs. If Tcw, will be inverted to Twc.")
    ap.add_argument("--reverse_bwd", action="store_true",
                    help="Reverse the backward list so its order matches forward indices (use if bwd was run N?1).")
    ap.add_argument("--try_axis_flip", action="store_true",
                    help="Also try 180 flips about x/y/z for backward trajectory.")
    ap.add_argument("--try_invert_bwd", action="store_true",
                    help="Also try inverting backward poses (if needed by exporter).")
    ap.add_argument("--save_json", type=str, default="",
                    help="Optional path to save final chosen variant results as JSON.")
    ap.add_argument("--save_aligned_bwd", type=str, default="",
                    help="Optional path to save backward trajectory after best constant flip and Sim(3) alignment.")
    args = ap.parse_args()

    # Load logs
    Twc_fwd, _ = read_poses_log(args.fwd)
    Twc_bwd, _ = read_poses_log(args.bwd)
    
    # --- 3D view: raw trajectories as read (no conversion/reversal) ---
    Pf_raw = traj_centers(Twc_fwd)
    Pb_raw = traj_centers(Twc_bwd)
    if len(Pf_raw) and len(Pb_raw):
        m = min(len(Pf_raw), len(Pb_raw))
        plot_two_trajs_3d(Pf_raw[:m], Pb_raw[:m], title="Raw 3D trajectories (as read)")

    # Trim to same length (we align per index)
    N = min(len(Twc_fwd), len(Twc_bwd))
    Twc_fwd = Twc_fwd[:N]
    Twc_bwd = Twc_bwd[:N]
    
    # --- 3D view: after pose_type conversion and optional reverse ---
    Pf_proc = traj_centers(Twc_fwd)
    Pb_proc = traj_centers(Twc_bwd)
    if len(Pf_proc) and len(Pb_proc):
        plot_two_trajs_3d(Pf_proc, Pb_proc, title="3D trajectories after pose_type/reverse")

    # Convert from Tcw -> Twc if needed
    if args.pose_type == "Tcw":
        Twc_fwd = invert_all(Twc_fwd)
        Twc_bwd = invert_all(Twc_bwd)

    # Reverse backward if it was run N->1
    if args.reverse_bwd:
        Twc_bwd = Twc_bwd[::-1]

    # Build variant list
    variants = [("bwd", Twc_bwd)]
    if args.try_axis_flip:
        variants += [
            ("bwd+x180", left_mult_all(Twc_bwd, RX_PI)),
            ("bwd+y180", left_mult_all(Twc_bwd, RY_PI)),
            ("bwd+z180", left_mult_all(Twc_bwd, RZ_PI)),
        ]
    if args.try_invert_bwd:
        Twc_bwd_inv = invert_all(Twc_bwd)
        variants.append(("bwd_inv", Twc_bwd_inv))
        if args.try_axis_flip:
            variants += [
                ("bwd_inv+x180", left_mult_all(Twc_bwd_inv, RX_PI)),
                ("bwd_inv+y180", left_mult_all(Twc_bwd_inv, RY_PI)),
                ("bwd_inv+z180", left_mult_all(Twc_bwd_inv, RZ_PI)),
            ]

    # Score each variant
    print("\n--- Testing backward interpretations ---")
    scored = []
    for label, seq in variants:
        res = fb_consistency(Twc_fwd, seq)
        rot_med = res["summary"]["rot_rad"]["med"]
        trans_med = res["summary"]["trans_mm"]["med"]
        # also show det of Rs (should be +1)
        Rs = np.array(res["sim3"]["R"])
        print(f"{label}: det(Rs)={np.linalg.det(Rs):+.3f}, "
              f"rot med(rad)={rot_med:.2f}, trans med(mm)={trans_med:.2f}")
        scored.append((label, seq, res, rot_med, trans_med))

    # Pick best: minimal rotation median, then translation median
    scored.sort(key=lambda x: (x[3], x[4]))
    best_label, best_seq, best_res, _, _ = scored[0]
    
    # --- NEW: plot aligned backward vs forward in the same figure ---
    s  = float(best_res["sim3"]["scale"])
    Rs = np.array(best_res["sim3"]["R"], dtype=np.float64)
    ts = np.array(best_res["sim3"]["t"], dtype=np.float64)

    Twc_b_aligned = [apply_similarity_on_Twc(T, s, Rs, ts) for T in best_seq]

    Pf_align = traj_centers(Twc_fwd)
    Pb_align = traj_centers(Twc_b_aligned)
    if len(Pf_align) and len(Pb_align):
        m = min(len(Pf_align), len(Pb_align))
        plot_two_trajs_3d(
            Pf_align[:m], Pb_align[:m],
            title="Aligned 3D trajectories (after Sim(3) optimisation)",
            labels=("forward", "backward (aligned)"),
            nticks=5
        )
    
    print("\n=== Forward-Backward Consistency (selected) ===")
    print(f"Variant: {best_label}")
    print(f"Frames used: {best_res['N']}")
    print(f"Sim(3) scale: {best_res['sim3']['scale']:.6f}")
    print("Translation gap (mm):", best_res["summary"]["trans_mm"])
    print("Rotation gap (rad):  ", best_res["summary"]["rot_rad"])

    # Save JSON if requested
    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "variant": best_label,
            "N": best_res["N"],
            "summary": best_res["summary"],
            "sim3": best_res["sim3"],
        }
        with open(args.save_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved results to {args.save_json}")

    # Save aligned backward trajectory if requested
    if args.save_aligned_bwd:
        s = float(best_res["sim3"]["scale"])
        Rs = np.array(best_res["sim3"]["R"], dtype=np.float64)
        ts = np.array(best_res["sim3"]["t"], dtype=np.float64)
        Twc_b_aligned = [apply_similarity_on_Twc(T, s, Rs, ts) for T in best_seq]
        write_poses_log(args.save_aligned_bwd, Twc_b_aligned)
        print(f"Wrote aligned backward trajectory to {args.save_aligned_bwd}")


if __name__ == "__main__":
    main()
