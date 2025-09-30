import os
import argparse
import shutil

def duplicate_and_reverse(folder):
    # List only .png files
    files = [f for f in os.listdir(folder) if f.endswith('.png')]
    
    # Sort files numerically
    files.sort(key=lambda x: int(os.path.splitext(x)[0]))
    
    n = len(files)
    print(f"Found {n} images.")

    # Copy each image with new reversed+offset name
    for filename in files:
        num = int(os.path.splitext(filename)[0])
        new_num = (n - 1 - num) + n  # reversed index + offset
        new_name = f"{new_num:06d}.png"
        old_path = os.path.join(folder, filename)
        new_path = os.path.join(folder, new_name)
        
        # Copy instead of rename
        shutil.copy2(old_path, new_path)
        print(f"Copied {filename} -> {new_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="Path to image folder")
    args = parser.parse_args()

    duplicate_and_reverse(args.folder)
