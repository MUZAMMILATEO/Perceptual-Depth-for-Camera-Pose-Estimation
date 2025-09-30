import os
import cv2
import numpy as np

def invert_mask(mask):
    ones_matrix = np.ones_like(mask) * 255
    inverted_mask = ones_matrix - mask
    return inverted_mask

def merge_mask_regions(mask, iterations=5):
    dilated_mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=iterations)
    return dilated_mask

def process_image_triplets(ref_dir, tar_dir, mask_dir, output_dir):
    target_images = sorted(os.listdir(os.path.join(tar_dir, 'color')))
    reference_images = sorted(os.listdir(os.path.join(ref_dir, 'color')))
    mask_images = sorted(os.listdir(os.path.join(mask_dir, 'mask')))

    for target_file, reference_file, mask_file in zip(target_images, reference_images, mask_images):
        # Load images
        target_image = cv2.imread(os.path.join(tar_dir, 'color', target_file))
        reference_image = cv2.imread(os.path.join(ref_dir, 'color', reference_file))
        mask = cv2.imread(os.path.join(mask_dir, 'mask', mask_file), cv2.IMREAD_GRAYSCALE)
        
        # Merge closely located mask regions
        merged_mask = merge_mask_regions(mask)

        # Invert the mask
        inverted_mask = invert_mask(merged_mask)

        # Ensure dimensions match
        reference_image = cv2.resize(reference_image, (target_image.shape[1], target_image.shape[0]))

        # Calculate destination point (center of the target image)
        dst_point = (int(target_image.shape[1] / 2), int(target_image.shape[0] / 2))

        # Perform seamless cloning
        result_image = cv2.seamlessClone(reference_image, target_image, inverted_mask, dst_point, cv2.MIXED_CLONE)

        # Specify the output file path
        output_file = os.path.join(output_dir, f"{target_file}")

        # Save the result image
        cv2.imwrite(output_file, result_image)

        print(f"Result image saved to: {output_file}")

if __name__ == "__main__":
    
    ref_dir  = '/home/khanm/workfolder/Endo-Depth-and-Motion/output/track8/'
    tar_dir  = '/home/khanm/workfolder/Endo-Depth-and-Motion/output/track5/'
    mask_dir = '/home/khanm/workfolder/Endo-Depth-and-Motion/output/track8/'
    
    output_dir = '/home/khanm/workfolder/Endo-Depth-and-Motion/output/track4/color/'

    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Process image triplets and save the output images
    process_image_triplets(ref_dir, tar_dir, mask_dir, output_dir)
