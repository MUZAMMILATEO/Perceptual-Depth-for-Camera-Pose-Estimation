import os
import argparse
import cv2
import numpy as np

def get_max_min_pixel_values(input_dir):
    # Get a list of all files in the input directory
    files = os.listdir(input_dir)
    files.sort(key=lambda x: int(x.split('.')[0]))
    
    # Iterate through each file in the directory
    for file in files:
        # Check if the file is an image (assuming it has .png extension)
        if file.endswith(".png"):
            # Construct the full path to the input image
            input_path = os.path.join(input_dir, file)
            
            # Open the input image using cv2
            image = cv2.imread(input_path, cv2.IMREAD_ANYDEPTH)
            
            # Get the maximum and minimum pixel values
            max_pixel_value = np.max(image)
            min_pixel_value = np.min(image)
            
            # Output the maximum and minimum pixel values for the current image
            print(f"Image: {file}, Max pixel value: {max_pixel_value}, Min pixel value: {min_pixel_value}")

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Get maximum and minimum pixel values of images in a directory")
    parser.add_argument("--input_dir", type=str, help="Path to the directory containing input images")
    args = parser.parse_args()
    
    # Get maximum and minimum pixel values of images in the input directory
    get_max_min_pixel_values(args.input_dir)
