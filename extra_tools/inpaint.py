import cv2
import numpy as np
import os

def detect_and_remove_specularities(image):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Threshold to detect specular highlights
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)

    # Inpainting to remove specular highlights
    inpainted_image = cv2.inpaint(image, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

    return inpainted_image

def enhance_image_contrast_CLAHE(image):
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # Apply CLAHE to the L channel
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    # Merge the channels back
    lab = cv2.merge((l, a, b))

    # Convert back to BGR color space
    enhanced_image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return enhanced_image
    
def enhance_image_contrast_HE(image):
    # Convert to HSV color space
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Apply histogram equalization to the V channel
    h, s, v = cv2.split(hsv)
    v = cv2.equalizeHist(v)

    # Merge the channels back
    hsv = cv2.merge((h, s, v))

    # Convert back to BGR color space
    enhanced_image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return enhanced_image

def enhance_image_contrast(image):
    # Apply gamma correction for contrast enhancement
    gamma = 1.5  # You can adjust the gamma value
    look_up_table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in np.arange(0, 256)]).astype("uint8")
    enhanced_image = cv2.LUT(image, look_up_table)

def compute_depth_maps(image):
    # Placeholder for depth estimation logic
    # Replace this with the actual depth estimation code
    depth_map = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
    return depth_map

def preprocess_and_compute_depth_maps(keyframe_folder, depth_map_folder):
    if not os.path.exists(depth_map_folder):
        os.makedirs(depth_map_folder)

    keyframe_files = sorted([os.path.join(keyframe_folder, f) for f in os.listdir(keyframe_folder) if f.endswith('.png')])

    for i, keyframe_file in enumerate(keyframe_files):
        image = cv2.imread(keyframe_file)
        preprocessed_image = detect_and_remove_specularities(image)
        # enhanced_image = enhance_image_contrast(preprocessed_image)
        # depth_map = compute_depth_maps(enhanced_image)
        depth_map_path = os.path.join(depth_map_folder, f'depth_{i:04d}.png')
        cv2.imwrite(depth_map_path, preprocessed_image)
        print(f'Computed depth map for keyframe {i+1}/{len(keyframe_files)}')

if __name__ == "__main__":
    keyframe_folder = '/home/khanm/workfolder/Muzammil_SLAM/output/track19/color/'
    depth_map_folder = '/home/khanm/workfolder/Muzammil_SLAM/output/track19/color0/'
    preprocess_and_compute_depth_maps(keyframe_folder, depth_map_folder)