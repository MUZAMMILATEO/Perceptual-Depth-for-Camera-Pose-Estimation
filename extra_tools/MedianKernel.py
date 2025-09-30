import os
import cv2

def apply_median_filter(input_dir, output_dir):
    # Ensure the output directory exists, create it if necessary
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get a list of all files in the input directory
    files = os.listdir(input_dir)

    # Iterate through each file in the input directory
    for file in files:
        # Check if the file is an image (ends with .png, .jpg, .jpeg, .bmp, etc.)
        if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            # Read the image as a 16-bit grayscale image
            img = cv2.imread(os.path.join(input_dir, file), cv2.IMREAD_UNCHANGED)

            # Apply median filter
            median_filtered_img = cv2.medianBlur(img, 45)  # Change the kernel size as needed

            # Save the filtered image with the same name
            cv2.imwrite(os.path.join(output_dir, file), median_filtered_img, [cv2.IMWRITE_PNG_COMPRESSION, 0])

            print(f"Processed and saved: {file}")

# Usage:
input_directory = '/home/khanm/workfolder/Muzammil_SLAM/output/track5/depth/'
output_directory = '/home/khanm/workfolder/Muzammil_SLAM/output/track5/depth_med/'

apply_median_filter(input_directory, output_directory)
