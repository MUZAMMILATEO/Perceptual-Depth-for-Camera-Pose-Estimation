import cv2
import numpy as np
import os

def stabilize_images(input_folder, output_folder):
    # Get list of image files in the input folder
    image_files = sorted([os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.endswith('.png')])

    # Read the first image
    prev_image = cv2.imread(image_files[0])
    prev_gray = cv2.cvtColor(prev_image, cv2.COLOR_BGR2GRAY)

    # Initialize transformations matrix
    transforms = []

    # Iterate over the remaining images
    for i in range(1, len(image_files)):
        # Read the next image
        curr_image = cv2.imread(image_files[i])
        curr_gray = cv2.cvtColor(curr_image, cv2.COLOR_BGR2GRAY)

        # Calculate optical flow between the previous and current image
        prev_points = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30, blockSize=3)
        curr_points, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_points, None)

        # Filter only valid points
        valid_prev_points = prev_points[status == 1]
        valid_curr_points = curr_points[status == 1]

        # Estimate transformation matrix (homography)
        H, _ = cv2.findHomography(valid_prev_points, valid_curr_points, cv2.RANSAC, 5.0)

        # Store the transformation
        transforms.append(H)

        # Update previous image and points
        prev_gray = curr_gray

    # Initialize the stabilized output folder
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Apply transformations to stabilize the sequence
    for i, image_file in enumerate(image_files):
        # Read the image
        image = cv2.imread(image_file)

        # Apply transformation to the image
        if i == 0:
            stabilized_image = image
        else:
            stabilized_image = cv2.warpPerspective(image, transforms[i-1], (image.shape[1], image.shape[0]))

        # Save the stabilized image
        output_path = os.path.join(output_folder, os.path.basename(image_file))
        cv2.imwrite(output_path, stabilized_image)

        # Display progress
        print(f'Stabilized {i+1}/{len(image_files)} images')

    print('Image stabilization completed.')

if __name__ == "__main__":
    input_folder = '/home/khanm/workfolder/Muzammil_SLAM/output/track21/color/'
    output_folder = '/home/khanm/workfolder/Muzammil_SLAM/output/track21/color0/'
    stabilize_images(input_folder, output_folder)
