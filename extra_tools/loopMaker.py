import os
import shutil
import numpy as np
from PIL import Image
import argparse

def reverse_and_save(rgb_path, depth_path, mask_path, txt_path):
    # Get sorted lists of files in each folder
    rgb_files = sorted([f for f in os.listdir(rgb_path) if f.endswith('.png')])
    depth_files = sorted([f for f in os.listdir(depth_path) if f.endswith('.npy')])
    mask_files = sorted([f for f in os.listdir(mask_path) if f.endswith('.png')])
    txt_files = sorted([f for f in os.listdir(txt_path) if f.endswith('.txt')])

    # Reverse the file order
    rgb_files.reverse()
    depth_files.reverse()
    mask_files.reverse()
    txt_files.reverse()

    # Number of original files
    num_files = len(rgb_files)

    # Process RGB files
    for i, file_name in enumerate(rgb_files):
        src_path = os.path.join(rgb_path, file_name)
        dest_path = os.path.join(rgb_path, f"{num_files + i:06}.png")
        shutil.copy(src_path, dest_path)

    # Process Depth files
    for i, file_name in enumerate(depth_files):
        src_path = os.path.join(depth_path, file_name)
        dest_path = os.path.join(depth_path, f"{num_files + i:06}.npy")
        depth_map = np.load(src_path)
        np.save(dest_path, depth_map)

    # Process Mask files
    for i, file_name in enumerate(mask_files):
        src_path = os.path.join(mask_path, file_name)
        dest_path = os.path.join(mask_path, f"{num_files + i:06}.png")
        mask_image = Image.open(src_path)
        mask_image.save(dest_path)

    # Process TXT files
    for i, file_name in enumerate(txt_files):
        src_path = os.path.join(txt_path, file_name)
        dest_path = os.path.join(txt_path, f"{num_files + i:06}.txt")
        shutil.copy(src_path, dest_path)

    print("Reversed files saved successfully!")

def main():
    parser = argparse.ArgumentParser(description="Reverse and save RGB images, depth maps, binary masks, and text files.")
    parser.add_argument('--rgb_path', type=str, required=True, help="Path to the folder containing RGB images.")
    parser.add_argument('--depth_path', type=str, required=True, help="Path to the folder containing depth maps.")
    parser.add_argument('--mask_path', type=str, required=True, help="Path to the folder containing binary masks.")
    parser.add_argument('--txt_path', type=str, required=True, help="Path to the folder containing text files.")

    args = parser.parse_args()

    reverse_and_save(args.rgb_path, args.depth_path, args.mask_path, args.txt_path)

if __name__ == "__main__":
    main()
