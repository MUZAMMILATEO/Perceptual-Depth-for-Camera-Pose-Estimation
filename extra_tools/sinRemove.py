import cv2
import numpy as np

def remove_sin_noise(depth_map_path, output_path):
    # Read depth map
    depth_map = cv2.imread(depth_map_path, cv2.IMREAD_UNCHANGED)

    # Convert depth map to float32
    depth_map = np.float32(depth_map)

    # Perform Fourier Transform
    f = np.fft.fft2(depth_map)
    fshift = np.fft.fftshift(f)

    # Define mask for noise removal
    rows, cols = depth_map.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.ones((rows, cols), np.uint8)
    radius = 50  # adjust this radius according to the frequency of the sinusoidal noise
    center = [crow, ccol]
    x, y = np.ogrid[:rows, :cols]
    mask_area = (x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius ** 2
    mask[mask_area] = 0

    # Apply the mask and inverse Fourier Transform
    fshift *= mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    # Convert the result back to uint16
    depth_map_filtered = np.uint16(img_back)

    # Save the filtered depth map
    cv2.imwrite(output_path, depth_map_filtered)

    print("Sinusoidal noise removed successfully!")

# Example usage
depth_map_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track14/depth/000000.png"
output_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track14/depth/000000.png"
remove_sin_noise(depth_map_path, output_path)
