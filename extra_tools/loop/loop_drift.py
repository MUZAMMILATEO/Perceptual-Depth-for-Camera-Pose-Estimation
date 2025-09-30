import os, glob
import cv2 as cv
import numpy as np
from pathlib import Path

# ----------------- Image retrieval (ORB) -----------------

def list_images(folder):
    exts = ('*.png','*.jpg','*.jpeg','*.bmp','*.tif','*.tiff')
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(files)

def orb_descriptors(img_paths, max_kp=2000):
    orb = cv.ORB_create(nfeatures=max_kp)
    descs = []
    for p in img_paths:
        im = cv.imread(p, cv.IMREAD_GRAYSCALE)
        if im is None:
            descs.append(None); continue
        kp, des = orb.detectAndCompute(im, None)
        # ensure float32/uint8 shape sanity; ORB returns uint8 already
        if des is None or des.shape[0] == 0:
            descs.append(None)
        else:
            descs.append(des)
    return descs
    

def detect_orb(img, nfeatures=2000):
    orb = cv.ORB_create(nfeatures=nfeatures)
    kp, des = orb.detectAndCompute(img, None)
    return kp, des

def match_orb(desc1, desc2, ratio=0.75):
    bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for mn in knn:
        if len(mn) < 2:
            continue
        m, n = mn
        if m.distance < ratio * n.distance:
            good.append(m)
    return good
    

def ransac_inliers(kp1, kp2, matches, reproj_thresh=2.0, conf=0.999):
    if len(matches) < 8:
        return [], None
    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
    F, mask = cv.findFundamentalMat(pts1, pts2, cv.FM_RANSAC, reproj_thresh, conf)
    if mask is None:
        return [], None
    inlier_matches = [m for m, keep in zip(matches, mask.ravel().tolist()) if keep]
    return inlier_matches, F

def visualise_loop_pairs(img_paths, loop_pairs, save_dir, max_pairs=6, min_good=120):
    """
    Save match visualisations for up to `max_pairs` loop pairs.
    Draw only RANSAC inliers (green). Also writes #matches info in filename.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for (i, j) in loop_pairs:
        if count >= max_pairs:
            break

        im1 = cv.imread(img_paths[i], cv.IMREAD_COLOR)
        im2 = cv.imread(img_paths[j], cv.IMREAD_COLOR)
        if im1 is None or im2 is None:
            continue

        gray1 = cv.cvtColor(im1, cv.COLOR_BGR2GRAY)
        gray2 = cv.cvtColor(im2, cv.COLOR_BGR2GRAY)

        kp1, des1 = detect_orb(gray1)
        kp2, des2 = detect_orb(gray2)
        if des1 is None or des2 is None:
            continue

        good = match_orb(des1, des2, ratio=0.75)
        if len(good) < min_good:
            # still show, but mark as weak
            pass

        inliers, F = ransac_inliers(kp1, kp2, good, reproj_thresh=2.0, conf=0.999)

        # Draw only inlier matches if we have them; otherwise draw "good"
        matches_to_draw = inliers if len(inliers) >= 8 else good

        vis = cv.drawMatches(
            im1, kp1, im2, kp2,
            matches_to_draw,
            None,
            matchColor=(0, 255, 0),
            singlePointColor=(255, 0, 0),
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        fname = f"loop_{i:06d}_{j:06d}_good{len(good)}_inl{len(inliers)}.jpg"
        cv.imwrite(str(save_dir / fname), vis)

        print(f"Saved: {save_dir / fname}  | good={len(good)}  inliers={len(inliers)}")
        count += 1


def candidate_loops(img_paths, min_gap=30, top_k=2, min_good=120):
    """
    Return list of (i,j) loop pairs with j>i+min_gap.
    Uses BF Hamming + Lowe ratio test. Keeps up to top_k per i.
    Robust to images with few/no matches.
    """
    descs = orb_descriptors(img_paths)
    bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)
    N = len(img_paths)
    pairs = []

    for i in range(N):
        if descs[i] is None: 
            continue
        candidates = []
        for j in range(i + min_gap, N):
            if descs[j] is None:
                continue

            # knnMatch can return a list of lists with length 0,1, or 2
            knn = bf.knnMatch(descs[i], descs[j], k=2)
            good = 0
            for mn in knn:
                if len(mn) < 2:
                    # not enough neighbours for ratio test
                    continue
                m, n = mn
                if m.distance < 0.75 * n.distance:
                    good += 1

            if good >= min_good:
                candidates.append((j, good))

        # keep top_k best by #good matches
        candidates.sort(key=lambda x: -x[1])
        for j, good in candidates[:top_k]:
            pairs.append((i, j))

    return pairs


# ----------------- Load poses from your txt -----------------

def read_poses_log(txt_path):
    """
    Reads poses from a text file with blocks:
      <i> <something> <something>
      4 lines of 4 floats (a 4x4 matrix)
    Returns: list of 4x4 numpy arrays (in metres).
    """
    poses = []
    frame_ids = []

    with open(txt_path, 'r') as f:
        lines = [ln.strip() for ln in f if ln.strip() != ""]

    i = 0
    while i < len(lines):
        # header line like: "0 0 1" or "1 1 2"
        header = lines[i].split()
        i += 1
        if len(header) < 1:
            break
        # parse an id if you want (optional)
        try:
            fid = int(header[0])
        except ValueError:
            fid = len(poses)  # fallback
        # read 4 lines of the 4x4 matrix
        if i + 3 >= len(lines):
            break
        M = []
        for _ in range(4):
            row = [float(x) for x in lines[i].split()]
            M.append(row)
            i += 1
        M = np.array(M, dtype=np.float64)
        # sanity: enforce shape and last row [0 0 0 1] if desired
        if M.shape == (4,4):
            poses.append(M)
            frame_ids.append(fid)

    # If headers weren't strictly increasing, sort by parsed frame id
    if len(frame_ids) == len(poses):
        order = np.argsort(frame_ids)
        poses = [poses[k] for k in order]

    return poses

# ----------------- Loop drift from poses -----------------

def rotation_angle_deg(R):
    v = (np.trace(R) - 1.0) * 0.5
    v = np.clip(v, -1.0, 1.0)
    return np.degrees(np.arccos(v))
    
def rotation_angle_rad(R):
    v = (np.trace(R) - 1.0) * 0.5
    v = np.clip(v, -1.0, 1.0)
    return np.arccos(v)  # radians

def loop_drift_stats(poses, loop_pairs, to_mm=True, pose_type="Twc", angle_unit="deg"):
    """
    pose_type: "Twc" (camera->world) or "Tcw" (world->camera)
    angle_unit: "deg" or "rad"
    """
    trans_drifts, rot_drifts, per_pair = [], [], []

    for (i, j) in loop_pairs:
        Ti, Tj = poses[i], poses[j]
        if pose_type == "Twc":
            dT = np.linalg.inv(Ti) @ Tj
        elif pose_type == "Tcw":
            dT = Tj @ np.linalg.inv(Ti)
        else:
            raise ValueError("pose_type must be 'Twc' or 'Tcw'")

        dR = dT[:3, :3]
        dt = dT[:3, 3]
        tnorm = float(np.linalg.norm(dt)) * (1000.0 if to_mm else 1.0)

        if angle_unit == "deg":
            rerr = float(rotation_angle_deg(dR))
        elif angle_unit == "rad":
            rerr = float(rotation_angle_rad(dR))
        else:
            raise ValueError("angle_unit must be 'deg' or 'rad'")

        trans_drifts.append(tnorm)
        rot_drifts.append(rerr)
        per_pair.append({"i": i, "j": j, "t_mm": tnorm, "r": rerr})

    def summ(a):
        a = np.array(a, dtype=float)
        if a.size == 0:
            return {"mean": np.nan, "med": np.nan, "p95": np.nan, "max": np.nan}
        return {
            "mean": float(a.mean()),
            "med":  float(np.median(a)),
            "p95":  float(np.percentile(a, 95)),
            "max":  float(a.max()),
        }

    return {
        "pairs": per_pair,
        "trans_mm": summ(trans_drifts),
        "rot": summ(rot_drifts),
        "num_loops": len(per_pair),
        "angle_unit": angle_unit
    }


# ----------------- Example usage -----------------
if __name__ == "__main__":
    # 1) point to your image folder (used only for loop mining)
    angle_unit="rad"
    img_dir = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/"
    imgs = list_images(img_dir)

    # 2) mine loop candidates
    loops = candidate_loops(imgs, min_gap=30, top_k=3, min_good=120)
    print(f"Found {len(loops)} loop pairs")
    
    # Save a few visualisations to check pairs are meaningful
    visualise_loop_pairs(
        img_paths=imgs,
        loop_pairs=loops,
        save_dir="/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/matched_pairs/",
        max_pairs=20,          # how many pairs to render
        min_good=120          # same threshold as mining (for info only)
    )

    # 3) load your 4x4 poses from the txt log (metres)
    poses_txt = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/map/VF/trajectory.txt"   # your file with '0 0 1' + 4x4 blocks, etc.
    poses = read_poses_log(poses_txt)

    # (Optional) ensure poses and images align
    if len(poses) != len(imgs):
        print(f"Warning: {len(poses)} poses vs {len(imgs)} images; using min length.")
        n = min(len(poses), len(imgs))
        poses = poses[:n]
        imgs  = imgs[:n]
        # Also filter loop pairs to < n
        loops = [(i,j) for (i,j) in loops if i < n and j < n]

    # 4) compute loop drift
    stats = loop_drift_stats(poses, loops, to_mm=True, pose_type="Tcw", angle_unit=angle_unit)
    print(f"#loops = {stats['num_loops']}")
    print("Translation drift (mm):", stats["trans_mm"])
    print(f"Rotation drift ({stats['angle_unit']}):", stats["rot"])
