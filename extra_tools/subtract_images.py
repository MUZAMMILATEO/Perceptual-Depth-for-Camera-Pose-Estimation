import os
import argparse
from PIL import Image
import numpy as np

def subtract_images(input_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    images = sorted([img for img in os.listdir(input_dir) if img.endswith('.png')])
    max_values = []
    min_values = []

    for i in range(1, len(images)):
        img1_path = os.path.join(input_dir, images[i-1])
        img2_path = os.path.join(input_dir, images[i])
        
        img1 = np.array(Image.open(img1_path).convert('RGB'))
        img2 = np.array(Image.open(img2_path).convert('RGB'))

        diff_img = img1.astype(np.int16) - img2.astype(np.int16)
        diff_img = np.clip(diff_img, 0, 255).astype(np.uint8)  # Clipping to ensure valid RGB range

        output_img = Image.fromarray(diff_img)
        output_img_path = os.path.join(output_dir, images[i])
        output_img.save(output_img_path)

        max_values.append(np.max(diff_img))
        min_values.append(np.min(diff_img))

    for i, img_name in enumerate(images[1:]):
        print(f'Image {img_name}: Max value = {max_values[i]}, Min value = {min_values[i]}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Subtract sequential RGB images and save the results.')
    parser.add_argument('--input_dir', type=str, required=True, help='Path to the input directory containing the RGB images')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to the output directory to save the subtracted images')
    
    args = parser.parse_args()
    
    subtract_images(args.input_dir, args.output_dir)
