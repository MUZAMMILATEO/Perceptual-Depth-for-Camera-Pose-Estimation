#!/usr/bin/env python3
import argparse
import os
import glob
import csv
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from torchvision.transforms import ToTensor
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips

# ------------------------- device -------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------- image utils -------------------------
def imread_color(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img

def to_rgb_uint8(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def to_lpips_tensor(img_bgr):
    """
    OpenCV BGR uint8 HxWx3 -> torch float tensor 1x3xHxW in [-1, 1] RGB
    """
    img_rgb = to_rgb_uint8(img_bgr)
    ten = ToTensor()(img_rgb).unsqueeze(0)     # [1,3,H,W], in [0,1]
    # ten = ten * 2.0 - 1.0                      # [-1,1]
    return ten

# ------------------------- metrics (single pair) -------------------------
def compute_ssim_psnr(img1_bgr, img2_bgr):
    if img1_bgr.shape != img2_bgr.shape:
        raise ValueError(f"Images must have same size. Got {img1_bgr.shape} vs {img2_bgr.shape}")
    img1_rgb = to_rgb_uint8(img1_bgr)
    img2_rgb = to_rgb_uint8(img2_bgr)

    # SSIM over RGB with channel_axis, data_range=255
    ssim_val = ssim(img1_rgb, img2_rgb, data_range=255, channel_axis=-1)
    # PSNR over RGB
    psnr_val = psnr(img1_rgb, img2_rgb, data_range=255)
    return float(ssim_val), float(psnr_val)

def compute_lpips_pair(img1_bgr, img2_bgr, model):
    if img1_bgr.shape != img2_bgr.shape:
        raise ValueError(f"Images must have same size for LPIPS. Got {img1_bgr.shape} vs {img2_bgr.shape}")
    t1 = to_lpips_tensor(img1_bgr).to(DEVICE)
    t2 = to_lpips_tensor(img2_bgr).to(DEVICE)
    with torch.no_grad():
        score = model(t1, t2).item()  # lower = more similar
    return float(score)

# ------------------------- normalisation -------------------------
def minmax_normalise(arr):
    """
    Returns values mapped to [0,1]. If constant, returns all 0.5.
    """
    arr = np.asarray(arr, dtype=float)
    mn, mx = arr.min(), arr.max()
    if not np.isfinite(mn) or not np.isfinite(mx):
        return np.zeros_like(arr)
    if mx - mn < 1e-12:
        return np.full_like(arr, 0.5)
    return (arr - mn) / (mx - mn)
    
def zscore(x):
    x = np.asarray(x, float)
    mu, sd = x.mean(), x.std()
    return (x - mu) / (sd + 1e-12)
    
# ------------------------- ema smoothing ------------------------- 
def ema_smooth(arr, alpha=0.1):
    """
    Exponential moving average smoothing.
    alpha in (0,1), higher=less smooth.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return arr
    smoothed = np.zeros_like(arr)
    smoothed[0] = arr[0]
    for i in range(1, len(arr)):
        smoothed[i] = alpha * arr[i] + (1 - alpha) * smoothed[i-1]
    return smoothed


# ------------------------- plotting -------------------------
def plot_series(indices, ssim_n, psnr_n, lpips_n, title="", save_path=""):
    plt.figure(figsize=(12, 4.5))
    x = np.asarray(indices)

    # Plot with thicker lines
    plt.plot(x, ssim_n, label="SSIM", linewidth=3.5)
    plt.plot(x, psnr_n, label="PSNR", linewidth=3.5)
    plt.plot(x, lpips_n, label="LPIPS (flipped)", linewidth=3.5)

    # Labels and title
    plt.xlabel("Frame Pair Index", fontsize=30, fontweight="bold")
    plt.ylabel("Z-scored Similarity", fontsize=30, fontweight="bold")
    # plt.title(title if title else "Standardised similarity metrics across consecutive pairs",
    #           fontsize=20, fontweight="bold")

    # Grid, legend, and tick style
    # plt.grid(alpha=0.3, linestyle="--", linewidth=1)
    leg = plt.legend(fontsize=16, frameon=True, edgecolor="black")
    for text in leg.get_texts():
        text.set_fontweight("bold")

    ax = plt.gca()
    # Major ticks: larger, thicker
    ax.tick_params(axis="both", which="major", labelsize=18, width=3, length=7)
    # Minor ticks: thicker, shorter
    ax.tick_params(axis="both", which="minor", width=5.5, length=5)

    # Thicken all spines
    for spine in ax.spines.values():
        spine.set_linewidth(3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


# ------------------------- folder mode -------------------------
def list_images(folder, exts=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, f"*{e}")))
    files = sorted(files)
    return files

def process_folder(folder, lpips_net="alex", save_plot="", save_csv=""):
    files = list_images(folder)
    if len(files) < 2:
        raise RuntimeError(f"Need at least 2 images in folder: {folder}")

    # Init LPIPS model once
    model = lpips.LPIPS(net=lpips_net).to(DEVICE)
    model.eval()

    ssim_vals, psnr_vals, lpips_vals, idx_pairs = [], [], [], []

    for i in range(len(files) - 1):
        f1, f2 = files[i], files[i+1]
        img1 = imread_color(f1)
        img2 = imread_color(f2)
        s, p = compute_ssim_psnr(img1, img2)
        l = compute_lpips_pair(img1, img2, model)
        ssim_vals.append(s)
        psnr_vals.append(p)
        lpips_vals.append(l)
        # Use the first frame index as the x (or you can use mid-point)
        idx_pairs.append(i)

    ssim_vals = np.asarray(ssim_vals)
    psnr_vals = np.asarray(psnr_vals)
    lpips_vals = np.asarray(lpips_vals)

    # Normalise SSIM and PSNR directly (higher=more similar)
    ssim_norm = zscore(ssim_vals)
    psnr_norm = zscore(psnr_vals)
    # Flip LPIPS so that higher=more similar (then normalise)
    lpips_sim = -lpips_vals
    lpips_norm = zscore(lpips_sim)
    
    # Apply EMA smoothing for visual clarity
    alpha = 0.1  # adjust: 0.05 = smoother, 0.2 = less smooth
    ssim_norm = ema_smooth(ssim_norm, alpha)
    psnr_norm = ema_smooth(psnr_norm, alpha)
    lpips_norm = ema_smooth(lpips_norm, alpha)

    # Optional CSV export
    if save_csv:
        os.makedirs(os.path.dirname(save_csv), exist_ok=True)
        with open(save_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair_index", "ssim", "psnr", "lpips", "ssim_norm", "psnr_norm", "lpips_norm"])
            for i, (s, p, l, sn, pn, ln) in enumerate(zip(ssim_vals, psnr_vals, lpips_vals,
                                                          ssim_norm, psnr_norm, lpips_norm)):
                w.writerow([idx_pairs[i], f"{s:.6f}", f"{p:.6f}", f"{l:.6f}",
                            f"{sn:.6f}", f"{pn:.6f}", f"{ln:.6f}"])

    # Plot
    title = f"Normalised similarity across consecutive pairs ({len(files)} frames)"
    plot_series(idx_pairs, ssim_norm, psnr_norm, lpips_norm, title=title, save_path=save_plot)

    # Also print quick summary
    def summ(a):
        return dict(mean=float(np.mean(a)), med=float(np.median(a)))
    print("Summary (raw):",
          {"SSIM": summ(ssim_vals), "PSNR": summ(psnr_vals), "LPIPS": summ(lpips_vals)})
    print("Summary (normalised [0,1], higher=more similar):",
          {"SSIM": summ(ssim_norm), "PSNR": summ(psnr_norm), "LPIPS*": summ(lpips_norm)})

# ------------------------- two-image mode -------------------------
def process_two_images(img1_path, img2_path, lpips_net="alex"):
    img1 = imread_color(img1_path)
    img2 = imread_color(img2_path)

    ssim_val, psnr_val = compute_ssim_psnr(img1, img2)
    print(f"SSIM: {ssim_val:.4f}")
    print(f"PSNR: {psnr_val:.2f} dB")

    model = lpips.LPIPS(net=lpips_net).to(DEVICE)
    model.eval()
    lpips_val = compute_lpips_pair(img1, img2, model)
    print(f"LPIPS ({lpips_net}): {lpips_val:.4f}  (lower = more similar)")

# ------------------------- main -------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Compare SSIM, PSNR, LPIPS on two images OR across a folder (consecutive pairs)."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--img_pair", nargs=2, metavar=("IMG1", "IMG2"),
                      help="Two-image mode: paths to two images.")
    mode.add_argument("--folder", type=str,
                      help="Folder containing a sequence of images for consecutive-pair analysis.")
    ap.add_argument("--lpips_net", type=str, default="alex",
                    choices=["alex", "vgg", "squeeze"],
                    help="Backbone for LPIPS (default: alex).")
    ap.add_argument("--save_plot", type=str, default="",
                    help="If set (PNG path), save the folder-mode plot.")
    ap.add_argument("--save_csv", type=str, default="",
                    help="If set (CSV path), write raw + normalised metrics for folder mode.")
    args = ap.parse_args()

    if args.img_pair:
        img1, img2 = args.img_pair
        process_two_images(img1, img2, lpips_net=args.lpips_net)
    else:
        process_folder(args.folder, lpips_net=args.lpips_net,
                       save_plot=args.save_plot, save_csv=args.save_csv)

if __name__ == "__main__":
    main()
