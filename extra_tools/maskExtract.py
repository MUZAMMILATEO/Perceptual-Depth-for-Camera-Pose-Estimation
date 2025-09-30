import os
import numpy
import cv2
import argparse

def compute_edges(mask):
    # Apply Canny edge detection to find edges
    edges = cv2.Canny(mask, 30, 100)
    return edges

def find_largest_contour(mask):
    # Find contours in the binary mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Check if contours list is empty
    if not contours:
        return numpy.zeros_like(mask)
    
    # Find the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    
    # Create a mask to store the final result
    final_mask = numpy.zeros_like(mask)
    
    # Draw the largest contour on the final mask
    cv2.drawContours(final_mask, [largest_contour], -1, 255, -1)
    
    final_mask = compute_edges(final_mask)
    
    return final_mask

def create_binary_mask(input_dir, output_dir):
    # Create the output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Get a list of all files in the input directory
    files = os.listdir(input_dir)

    # Iterate through each file in the directory
    for file in files:
        # Check if the file is an image (assuming it has .png extension)
        if file.endswith(".png"):
            # Construct the full path to the input image
            input_path = os.path.join(input_dir, file)
            
            # Read the input image
            image = cv2.imread(input_path)
            
            # Display the shape of the image
            print(f"Image shape: {image.shape}")
            
            if False:
                # Convert the image to HSV color space
                hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
                # Define the lower and upper bounds for red color in HSV
                lower_red = (0, 100, 100)
                upper_red = (10, 255, 255)
            
                # Threshold the HSV image to get only red regions
                red_mask = cv2.inRange(hsv_image, lower_red, upper_red)
            
                # Save the binary mask in the output directory with the same name
                output_path = os.path.join(output_dir, file)
                cv2.imwrite(output_path, red_mask)
                
            else:
                # Extract red, green, and blue channels
                red_channel = image[:,:,2]
                green_channel = image[:,:,1]
                blue_channel = image[:,:,0]
            
                # Create binary mask based on equality of intensity values
                binary_mask = numpy.where((red_channel == green_channel) & (green_channel == blue_channel), 0, 255).astype(numpy.uint8)
                
                # Perform morphological operations to eliminate unwanted white pixels
                kernel = numpy.ones((5, 5), numpy.uint8)
                binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
                binary_mask = cv2.erode(binary_mask, kernel, iterations=1)
                
                # Remove open regions
                binary_mask = find_largest_contour(binary_mask)
                binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
                binary_mask = cv2.erode(binary_mask, kernel, iterations=1)
            
                # Save the binary mask in the output directory with the same name
                output_path = os.path.join(output_dir, file)
                cv2.imwrite(output_path, binary_mask)

if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Create binary masks from red outlines in MRI scan slices")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to the input directory containing MRI scan slices")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output directory to save binary masks")
    args = parser.parse_args()
    
    create_binary_mask(args.input_dir, args.output_dir)

# python maskExtract.py --input_dir /home/khanm/workfolder/Muzammil_SLAM/extra_tools/input/ --output_dir /home/khanm/workfolder/Muzammil_SLAM/extra_tools/output/
