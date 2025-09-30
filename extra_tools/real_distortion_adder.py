#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import glob
import cv2 as cv
import numpy as np


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_images(input_dir):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for e in exts:
        files.extend(glob.glob(str(Path(input_dir) / e)))
    # sort by filename to preserve frame order
    files = sorted(files)
    if not files:
        raise FileNotFoundError(f"No images found in: {input_dir}")
    return files


# ---------- Distortions ----------

def apply_gaussian_blurs(img_bgr, kernel_sizes=(3, 5, 7, 9)):
    """Return dict: {f'k{ks}': blurred_img}."""
    out = {}
    for ks in kernel_sizes:
        if ks % 2 == 0 or ks <= 1:
            continue
        out[f'k{ks}'] = cv.GaussianBlur(img_bgr, (ks, ks), 0)
    return out


def adjust_brightness_contrast_gamma(img_bgr, sets):
    """
    sets: list of dicts with keys: name, alpha (contrast), beta (brightness), gamma (gamma)
      - output = ((img * alpha + beta)/255) ** (1/gamma) * 255
    """
    out = {}
    img = img_bgr.astype(np.float32)

    for cfg in sets:
        name = cfg["name"]
        alpha = float(cfg.get("alpha", 1.0))  # contrast
        beta  = float(cfg.get("beta", 0.0))   # brightness (add)
        gamma = float(cfg.get("gamma", 1.0))  # gamma (>1 darker pre-gamma, then corrected)

        lin = img * alpha + beta
        lin = np.clip(lin, 0, 255)

        # gamma correction (assume input in [0,255])
        if gamma != 1.0:
            norm = lin / 255.0
            # avoid negative due to rounding
            norm = np.clip(norm, 0.0, 1.0)
            g = np.power(norm, 1.0 / gamma) * 255.0
        else:
            g = lin

        out[name] = np.clip(g, 0, 255).astype(np.uint8)
    return out


def perlin_like_noise(h, w, octaves=4, base_scale=128, persistence=0.5):
    """
    Simple multi-octave smooth noise (Perlin-like) using resized random fields.
    Returns float32 noise in [0,1].
    """
    noise = np.zeros((h, w), dtype=np.float32)
    amp_sum = 0.0
    scale = base_scale
    amp = 1.0

    for _ in range(octaves):
        # small random grid
        gh = max(1, h // scale)
        gw = max(1, w // scale)
        grid = np.random.rand(gh, gw).astype(np.float32)

        # upscale smoothly
        resized = cv.resize(grid, (w, h), interpolation=cv.INTER_CUBIC)

        noise += amp * resized
        amp_sum += amp
        amp *= persistence
        scale = max(2, scale // 2)

    # normalize to [0,1]
    if amp_sum > 0:
        noise /= amp_sum
    noise = cv.GaussianBlur(noise, (0, 0), sigmaX=3, sigmaY=3)
    noise = np.clip(noise, 0.0, 1.0)
    return noise


def apply_smoke_fog(img_bgr, strengths=(0.2, 0.4, 0.6), fog_color=(255, 255, 255)):
    """
    Add smoke-like fog using smooth noise mask as alpha.
    strengths: blend strengths (0..1).
    """
    h, w = img_bgr.shape[:2]
    out = {}
    # One noise per image keeps spatial consistency
    noise = perlin_like_noise(h, w, octaves=4, base_scale=max(16, min(h, w)//8), persistence=0.55)

    fog = np.full_like(img_bgr, fog_color, dtype=np.uint8)
    img_f = img_bgr.astype(np.float32)
    fog_f = fog.astype(np.float32)

    for s in strengths:
        # alpha per-pixel in [0, s]
        alpha = (noise * s).astype(np.float32)  # HxW
        alpha3 = np.dstack([alpha, alpha, alpha])  # HxWx3
        blended = img_f * (1.0 - alpha3) + fog_f * alpha3
        out[f'level_{s:.2f}'] = np.clip(blended, 0, 255).astype(np.uint8)

    return out


# ---------- Pipeline ----------

def main():
    parser = argparse.ArgumentParser(description="Apply synthetic distortions to an image sequence.")
    parser.add_argument("-i", "--input_dir", required=True, help="Path to folder with input frames.")
    parser.add_argument("-o", "--output_dir", required=True, help="Path to output root folder.")
    parser.add_argument("--blur_kernels", type=int, nargs="+", default=[3, 5, 7, 9],
                        help="Odd kernel sizes for Gaussian blur.")
    parser.add_argument("--smoke_strengths", type=float, nargs="+", default=[0.2, 0.4, 0.6],
                        help="Fog strengths (0..1).")
    # Illumination presets (you can tweak these)
    parser.add_argument("--illum_presets", action="store_true",
                        help="Use default illumination presets (recommended).")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_root = Path(args.output_dir)
    ensure_dir(output_root)

    # Prepare output dirs
    blur_root = output_root / "blur"
    illum_root = output_root / "illumination"
    smoke_root = output_root / "smoke"
    for p in [blur_root, illum_root, smoke_root]:
        ensure_dir(p)

    # Illumination configurations
    if args.illum_presets:
        illum_cfgs = [
            {"name": "bright_+25pct",    "alpha": 1.0,  "beta": 255*0.25, "gamma": 1.0},   # brighten add
            {"name": "dark_-25pct",      "alpha": 1.0,  "beta": -255*0.25, "gamma": 1.0},  # darken add
            {"name": "contrast_x1.3",    "alpha": 1.3,  "beta": 0.0, "gamma": 1.0},        # contrast up
            {"name": "contrast_x0.8",    "alpha": 0.8,  "beta": 0.0, "gamma": 1.0},        # contrast down
            {"name": "gamma_1.5_darker", "alpha": 1.0,  "beta": 0.0, "gamma": 1.5},        # gamma darker
            {"name": "gamma_0.7_brighter","alpha": 1.0, "beta": 0.0, "gamma": 0.7},        # gamma brighter
        ]
    else:
        # Simple defaults
        illum_cfgs = [
            {"name": "bright_+20pct", "alpha": 1.0, "beta": 255*0.20, "gamma": 1.0},
            {"name": "dark_-20pct",   "alpha": 1.0, "beta": -255*0.20, "gamma": 1.0},
            {"name": "contrast_x1.2", "alpha": 1.2, "beta": 0.0, "gamma": 1.0},
        ]

    images = list_images(input_dir)
    print(f"Found {len(images)} images in {input_dir}")

    # Pre-create subfolders for readability (optional)
    for ks in args.blur_kernels:
        if ks % 2 == 1 and ks > 1:
            ensure_dir(blur_root / f"k{ks}")
    for c in illum_cfgs:
        ensure_dir(illum_root / c["name"])
    for s in args.smoke_strengths:
        ensure_dir(smoke_root / f"level_{s:.2f}")

    for idx, f in enumerate(images):
        img = cv.imread(f, cv.IMREAD_COLOR)
        if img is None:
            print(f"Warning: failed to read {f}, skipping.")
            continue

        fname = Path(f).name

        # ---- Blur ----
        blurs = apply_gaussian_blurs(img, kernel_sizes=args.blur_kernels)
        for name, bimg in blurs.items():
            cv.imwrite(str(blur_root / name / fname), bimg)

        # ---- Illumination ----
        illum = adjust_brightness_contrast_gamma(img, illum_cfgs)
        for name, iimg in illum.items():
            cv.imwrite(str(illum_root / name / fname), iimg)

        # ---- Smoke ----
        smokes = apply_smoke_fog(img, strengths=tuple(args.smoke_strengths))
        for name, simg in smokes.items():
            cv.imwrite(str(smoke_root / name / fname), simg)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(images):
            print(f"Processed {idx+1}/{len(images)}")

    print("\nDone.")
    print(f"Blurred sequences:       {blur_root}")
    print(f"Illumination sequences:  {illum_root}")
    print(f"Smoke/fog sequences:     {smoke_root}")


if __name__ == "__main__":
    main()
