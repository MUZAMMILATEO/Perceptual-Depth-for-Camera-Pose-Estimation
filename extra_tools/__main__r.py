import cv2
import numpy as np
import math
    

def invert_mask(mask):
    # Create a matrix of all ones with the same shape as the input mask
    ones_matrix = np.ones_like(mask) * 255
    
    # Subtract the input mask from the ones matrix
    inverted_mask = ones_matrix - mask
    
    return inverted_mask
    

def merge_mask_regions(mask, iterations=5):
    # Perform dilation to close small gaps between mask regions
    dilated_mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=iterations)
    
    # Perform erosion to smoothen the edges and merge closely located regions
    # merged_mask = cv2.erode(dilated_mask, np.ones((3, 3), np.uint8), iterations=iterations)
    
    return dilated_mask
    
    
def blur_boundary(mask, blur_kernel_size=11):
    blurred_mask = cv2.GaussianBlur(mask, (blur_kernel_size, blur_kernel_size), 0)
    return blurred_mask


# Example usage
if __name__ == "__main__":

    # Load the reference, target, and mask images
    target_image= cv2.imread('/home/khanm/workfolder/Endo-Depth-and-Motion/output/track7/color/000000.png')
    reference_image = cv2.imread('/home/khanm/workfolder/Endo-Depth-and-Motion/output/track8/color/000000.png')
    mask = cv2.imread('/home/khanm/workfolder/Endo-Depth-and-Motion/output/track8/mask/000000.png', cv2.IMREAD_GRAYSCALE)
    
    # Merge closely located mask regions
    merged_mask = merge_mask_regions(mask)

    # Invert the mask
    inverted_mask = invert_mask(merged_mask)
    
    blurred_mask = blur_boundary(inverted_mask)

    # Ensure dimensions match
    reference_image = cv2.resize(reference_image, (target_image.shape[1], target_image.shape[0]))

    # The location of the center of the src in the dst
    width, height, channels = target_image.shape
    dst_point = (int(height / 2), int(width / 2))  # Ensure integer coordinates

    # Perform seamless cloning
    result_image = cv2.seamlessClone(reference_image, target_image, blurred_mask, dst_point, cv2.MIXED_CLONE)

    # Specify the output file path
    output_file = '/home/khanm/workfolder/Endo-Depth-and-Motion/extra_tools/result_image.png'

    # Save the result image
    cv2.imwrite(output_file, result_image)

    print(f"Result image saved to: {output_file}")
    