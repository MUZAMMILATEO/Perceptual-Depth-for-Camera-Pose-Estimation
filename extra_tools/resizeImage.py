import os
import argparse
from PIL import Image
import cv2

def resize_and_multiply_images(input_dir, output_size, constant):
    # Get a list of all files in the input directory
    files = os.listdir(input_dir)
    
    # Iterate through each file in the directory
    for file in files:
        # Check if the file is an image (assuming it has .png extension)
        if file.endswith(".png") or file.endswith(".jpg"):
            # Construct the full path to the input image
            input_path = os.path.join(input_dir, file)
            
            if True:
                # Open the input image using PIL
                image = Image.open(input_path)
                print("image mode: {}".format(image.mode))
            
                # Resize the image
                resized_image = image.resize(output_size, Image.LANCZOS)
            
                # Multiply each pixel value by the constant
                resized_image = resized_image.point(lambda x: x * constant)
            
                # Save the resized and multiplied image at the same location with the same name
                resized_image.save(input_path)
                
            else:
                # Open the input image using OpenCV
                image = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
                print("image shape: {}".format(image.shape))
            
                # Resize the image
                resized_image = cv2.resize(image, output_size, interpolation=cv2.INTER_LANCZOS4)
            
                # Save the resized and multiplied image at the same location with the same name
                cv2.imwrite(input_path, resized_image)

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Resize and multiply images in a directory")
    parser.add_argument("--input_dir", type=str, help="Path to the directory containing input images")
    parser.add_argument("--width", type=int, required=True, help="Desired width of the output images")
    parser.add_argument("--height", type=int, required=True, help="Desired height of the output images")
    parser.add_argument("--constant", type=float, required=True, help="Constant to multiply each pixel value by")
    args = parser.parse_args()
    
    # Desired output size (width, height)
    output_size = (args.width, args.height)
    
    # Resize and multiply images in the input directory
    resize_and_multiply_images(args.input_dir, output_size, args.constant)

