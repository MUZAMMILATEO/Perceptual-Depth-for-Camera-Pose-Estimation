import os
import glob

def reverse_rename_images(folder, ext=".png", pad=6, dry_run=False):
    """
    Reverse rename images in a folder: 000000.png -> last.png, etc.

    Args:
        folder (str): Path to the folder with images.
        ext (str): Extension of images (default: .png).
        pad (int): Zero-padding width in names (default: 6 -> 000000.png).
        dry_run (bool): If True, just print rename plan without applying.

    Example:
        reverse_rename_images("/path/to/images", ext=".png", pad=6)
    """
    # 1. Collect images sorted by filename
    files = sorted(glob.glob(os.path.join(folder, f"*{ext}")))
    N = len(files)
    if N == 0:
        print("No files found.")
        return

    print(f"Found {N} images.")

    # 2. Compute new names in reversed order
    renames = []
    for new_idx, old_path in enumerate(reversed(files)):
        new_name = str(new_idx).zfill(pad) + ext
        new_path = os.path.join(folder, new_name)
        renames.append((old_path, new_path))

    # 3. Temporary renaming to avoid overwrites
    for old, new in renames:
        tmp = new + ".tmp"
        if not dry_run:
            os.rename(old, tmp)

    for _, new in renames:
        tmp = new + ".tmp"
        if not dry_run:
            os.rename(tmp, new)

    # 4. Print results
    for old, new in renames:
        print(f"{os.path.basename(old)} -> {os.path.basename(new)}")

    print("Renaming completed." if not dry_run else "Dry-run completed.")

if __name__ == "__main__":
    # Example usage:
    folder = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/"
    reverse_rename_images(folder, ext=".png", pad=6, dry_run=False)
