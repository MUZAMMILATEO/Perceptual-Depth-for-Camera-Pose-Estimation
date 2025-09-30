import os
import cv2
import argparse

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

        print(f"Processed {filename}")

def main():
    parser = argparse.ArgumentParser(description='Crop images in a directory.')
    parser.add_argument('--directory', type=str, help='Path to the directory containing images')
    parser.add_argument('--top', type=int, default=0, help='Number of rows to crop from the top')
    parser.add_argument('--bottom', type=int, default=0, help='Number of rows to crop from the bottom')
    parser.add_argument('--left', type=int, default=0, help='Number of columns to crop from the left')
    parser.add_argument('--right', type=int, default=0, help='Number of columns to crop from the right')
    args = parser.parse_args()
    
    crop_images(args.directory, args.top, args.bottom, args.left, args.right)

if __name__ == "__main__":
    main()
