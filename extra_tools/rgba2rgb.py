import os
import argparse
from PIL import Image

def convert_rgba_to_rgb(input_dir):
    # List all files in the directory
    files = os.listdir(input_dir)

    # Filter only image files
    image_files = [f for f in files if f.endswith('.png') or f.endswith('.jpg') or f.endswith('.jpeg')]

    # Convert RGBA to RGB for each image
    for image_file in image_files:
        image_path = os.path.join(input_dir, image_file)
        img = Image.open(image_path)
        
        # Convert RGBA to RGB
        if img.mode == 'RGBA':
            rgb_img = img.convert('RGB')
            rgb_img.save(image_path)
            print(f"Converted {image_file} from RGBA to RGB")
        else:
            print(f"Skipping {image_file}: Already in RGB format")

def main():
    parser = argparse.ArgumentParser(description='Convert RGBA images to RGB in a directory.')
    parser.add_argument('input_dir', type=str, help='Path to the directory containing images')
    args = parser.parse_args()
    
    convert_rgba_to_rgb(args.input_dir)

if __name__ == "__main__":
    main()
