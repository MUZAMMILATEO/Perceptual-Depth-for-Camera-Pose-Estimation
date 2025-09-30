import os
import argparse
from PIL import Image
import cv2

def rename_images(directory, k):
    # List all files in the directory
    files = os.listdir(directory)

    # Sort files numerically
    files.sort(key=lambda x: int(x.split('.')[0]))
    # files.sort(key=lambda x: int(x.split('.')[0].split('-')[1].split('_')[0]))
    # files.sort(key=lambda x: int(x.split('-')[1].split('.')[0]))

    # Rename files
    for i, filename in enumerate(files, start=0):
        # Generate the new filename with leading zeros
        new_filename = '{:06d}.png'.format(i)

        # Full path to the file
        src = os.path.join(directory, filename)
        dst = os.path.join(directory, new_filename)

        # Rename the file
        os.rename(src, dst)
        print(f"Renamed {filename} to {new_filename}")
        

def crop_images(directory, top, bottom, left, right):
    # List all files in the directory
    files = os.listdir(directory)

    # Process each image
    for filename in files:
        # Load image
        img_path = os.path.join(directory, filename)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

        # Crop image
        cropped_img = img[top:img.shape[0]-bottom, left:img.shape[1]-right]

        # Save cropped image
        cv2.imwrite(img_path, cropped_img)
        
        print(f"Processed {filename} has shape {cropped_img.shape}")
        

def resize_and_multiply_images(input_dir, output_size, constant):
    # Get a list of all files in the input directory
    files = os.listdir(input_dir)
    
    # Iterate through each file in the directory
    for file in files:
        # Check if the file is an image (assuming it has .png extension)
        if file.endswith(".png") or file.endswith(".jpg"):
            # Construct the full path to the input image
            input_path = os.path.join(input_dir, file)
            
            if False:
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
            
                # Resize the image
                resized_image = cv2.resize(image, output_size, interpolation=cv2.INTER_LANCZOS4)
                
                print("New shape of {}: {}".format(file, resized_image.shape))
            
                # Save the resized and multiplied image at the same location with the same name
                cv2.imwrite(input_path, resized_image)
                

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Resize and multiply images in a directory")
    parser.add_argument("--k", type=int, default=1, help="color = 1 and depth = 2 for nyu dataset")
    parser.add_argument("--input_dir", type=str, help="Path to the directory containing input images")
    parser.add_argument("--width", type=int, required=True, help="Desired width of the output images")
    parser.add_argument("--height", type=int, required=True, help="Desired height of the output images")
    parser.add_argument("--constant", type=float, required=True, help="Constant to multiply each pixel value by")
    parser.add_argument('--top', type=int, default=0, help='Number of rows to crop from the top')
    parser.add_argument('--bottom', type=int, default=0, help='Number of rows to crop from the bottom')
    parser.add_argument('--left', type=int, default=0, help='Number of columns to crop from the left')
    parser.add_argument('--right', type=int, default=0, help='Number of columns to crop from the right')
    args = parser.parse_args()
    
    # Rename the files
    rename_images(args.input_dir, args.k)
    
    # Crop out the margins
    crop_images(args.input_dir, args.top, args.bottom, args.left, args.right)
    
    # Desired output size (width, height)
    output_size = (args.width, args.height)
    
    # Resize output
    resize_and_multiply_images(args.input_dir, output_size, args.constant)
