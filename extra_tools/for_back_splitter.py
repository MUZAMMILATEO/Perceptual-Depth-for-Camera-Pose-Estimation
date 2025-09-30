#!/usr/bin/env python3
import os
import argparse
import numpy as np

def read_trajectory_blocks(path):
    """
    Read trajectory.txt as repeating 5-line blocks:
      - 1 header line: three integers (e.g., '0 0 1')
      - 4 lines: 4x4 pose matrix rows (floats)
    Returns a list of blocks, where each block is a list of 5 strings (with trailing newlines).
    """
    blocks = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0
    n = len(lines)
    while i < n:
        while i < n and lines[i].strip() == "":
            i += 1
        if i >= n:
            break

        header = lines[i]
        i += 1

        if i + 3 >= n:
            raise ValueError("Unexpected end of file while reading a pose block.")
        pose_lines = lines[i:i+4]
        i += 4

        blocks.append([header] + pose_lines)

    return blocks


def write_blocks(blocks, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for block in blocks:
            for line in block:
                f.write(line)


def write_blocks_with_reindexed_headers(blocks, out_path):
    """
    Write blocks but replace each header with sequential identifiers:
      0 0 1
      1 1 2
      ...
    Pose lines are written unchanged.
    """
    with open(out_path, "w", encoding="utf-8") as f:
        for i, block in enumerate(blocks):
            new_header = f"{i} {i} {i+1}\n"
            f.write(new_header)
            for line in block[1:]:
                f.write(line)


# ---------------------- NEW: pose normalization helpers ----------------------

def block_to_matrix(block):
    """Convert a [header, row1, row2, row3, row4] block to a 4x4 numpy array."""
    M = np.zeros((4,4), dtype=np.float64)
    for r in range(4):
        M[r, :] = np.fromstring(block[1 + r], sep=' ')
    return M

def matrix_to_pose_lines(M, fmt="{:.8f}"):
    """Convert a 4x4 matrix to 4 text lines with given float format, each ending with newline."""
    lines = []
    for r in range(4):
        lines.append(" ".join(fmt.format(x) for x in M[r, :]) + "\n")
    return lines

def invert_T(T):
    """Invert a 4x4 rigid transform with last row [0 0 0 1]."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti

def normalize_bwd_file_in_place(bwd_path):
    """
    Load bwd.txt, compute T0_inv from the first pose, left-multiply all poses:
      T'_k = T0_inv @ T_k
    Overwrite bwd.txt with the rebased poses and the SAME reindexed headers.
    """
    blocks = read_trajectory_blocks(bwd_path)
    if not blocks:
        raise ValueError("bwd.txt has no pose blocks.")

    # First pose
    T0 = block_to_matrix(blocks[0])
    T0_inv = invert_T(T0)

    # Rebase all poses
    new_blocks = []
    for i, blk in enumerate(blocks):
        header = f"{i} {i} {i+1}\n"  # keep the sequential header convention
        T = block_to_matrix(blk)
        Tn = T0_inv @ T
        pose_lines = matrix_to_pose_lines(Tn)
        new_blocks.append([header] + pose_lines)

    # Overwrite
    write_blocks(new_blocks, bwd_path)


# ---------------------- Main logic ----------------------

def split_trajectory_file(
    traj_path="/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/map/VF/trajectory.txt",
    fwd_out=None,
    bwd_out=None,
    normalize_bwd=True,
):
    if fwd_out is None or bwd_out is None:
        base_dir = os.path.dirname(traj_path)
        fwd_out = fwd_out or os.path.join(base_dir, "fwd.txt")
        bwd_out = bwd_out or os.path.join(base_dir, "bwd.txt")

    blocks = read_trajectory_blocks(traj_path)
    total = len(blocks)
    if total == 0:
        raise ValueError("No blocks found in trajectory file.")
    if total % 2 != 0:
        raise ValueError(f"Expected an even number of blocks, got {total}.")

    half = total // 2
    fwd_blocks = blocks[:half]
    bwd_blocks = blocks[half:]

    # Write fwd as-is
    write_blocks(fwd_blocks, fwd_out)
    # Write bwd with reindexed headers
    write_blocks_with_reindexed_headers(bwd_blocks, bwd_out)

    # NEW: normalize bwd so its first pose becomes identity
    if normalize_bwd:
        normalize_bwd_file_in_place(bwd_out)

    print(f"Parsed {total} blocks from: {traj_path}")
    print(f"Wrote first {half} blocks to: {fwd_out}")
    print(f"Wrote last  {total - half} blocks to: {bwd_out}"
          f"{' (rebased to identity)' if normalize_bwd else ''}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split trajectory.txt into fwd.txt and bwd.txt; "
                    "bwd headers reindexed and optionally rebased to identity."
    )
    parser.add_argument("--traj",
                        default="/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/map/VF/trajectory.txt",
                        help="Path to trajectory.txt (default: fixed location)")
    parser.add_argument("--fwd", default=None, help="Output path for fwd.txt (default: same folder as trajectory)")
    parser.add_argument("--bwd", default=None, help="Output path for bwd.txt (default: same folder as trajectory)")
    parser.add_argument("--no_normalize_bwd", action="store_true",
                        help="Do NOT rebase bwd.txt to make its first pose identity.")
    args = parser.parse_args()

    split_trajectory_file(args.traj, args.fwd, args.bwd, normalize_bwd=not args.no_normalize_bwd)
