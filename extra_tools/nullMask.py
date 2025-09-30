import os
from PIL import Image
import argparse

def create_zero_image(input_dir, output_dir):
    # Get a list of all files in the input directory
    files = os.listdir(input_dir)
    
    # Iterate through each file in the directory
    for file in files:
        # Check if the file is an image (assuming it has .png extension)
        if file.endswith(".png") or file.endswith(".jpg"):
            # Construct the full path to the input image
            input_path = os.path.join(input_dir, file)
            
            # Open the input image using PIL
            input_image = Image.open(input_path)
            
            # Create a new grayscale image with all zeros
            zero_image = Image.new("L", input_image.size, color=0)
            
            # Construct the full path to save the output image with .png extension
            output_path = os.path.join(output_dir, os.path.splitext(file)[0] + ".png")
            
            # Save the zero image with the same name as the input image and with .png extension
            zero_image.save(output_path)

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Create zero images with the same names as input images")
    parser.add_argument("--input_dir", type=str, help="Path to the directory containing input images")
    parser.add_argument("--output_dir", type=str, help="Path to save the output zero images")
    args = parser.parse_args()
    
    # Create zero images with the same names as input images
    create_zero_image(args.input_dir, args.output_dir)
