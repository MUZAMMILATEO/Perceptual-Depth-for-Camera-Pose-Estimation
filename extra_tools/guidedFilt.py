import cv2
import os
import argparse
import numpy

def guided_filter_depth(guidance_image, depth_map, radius=4, epsilon=0.0001):
    """
    Applies guided filtering to a depth map using a guidance image.

    Args:
        guidance_image: The high-quality image used for guidance (numpy array).
        depth_map: The input depth map (numpy array).
        radius: Radius of the filtering window (default: 4).
        epsilon: Regularization parameter (default: 0.0001).

    Returns:
        The filtered depth map (numpy array).
    """

    # Ensure guidance_image and depth_map have the same data type and channels
    guidance_image = guidance_image.astype(numpy.float32)
    depth_map = depth_map.astype(numpy.float32)

    if guidance_image.ndim == 3 and depth_map.ndim == 2:
        guidance_image = cv2.cvtColor(guidance_image, cv2.COLOR_BGR2GRAY)

    # Check if OpenCV version supports guidedFilter (introduced in OpenCV 3.4)
    if not hasattr(cv2, 'ximgproc'):
        raise RuntimeError("OpenCV version must support guidedFilter (OpenCV 3.4 or later).")

    return cv2.ximgproc.guidedFilter(guidance_image, depth_map, radius, epsilon)


def median_filter_depth(depth_map, kernel_size=5):
    """
    Applies median filtering to a depth map.

    Args:
        depth_map: The input depth map (numpy array).
        kernel_size: The size of the median filter kernel (default: 5).

    Returns:
        The filtered depth map (numpy array).
    """
    return cv2.medianBlur(depth_map.astype(numpy.float32), kernel_size)
    

def gaussian_filter_depth(depth_map, sigma=3):
    """
    Applies Gaussian filtering to a depth map.

    Args:
        depth_map: The input depth map (numpy array).
        sigma: Standard deviation of the Gaussian kernel (default: 1).

    Returns:
        The filtered depth map (numpy array).
    """
    return cv2.GaussianBlur(depth_map.astype(numpy.float32), (0, 0), sigma)


def process_depth_maps(depth_folder, color_folder, filter_type="guided", radius=4, epsilon=0.0001):
    """
    Processes depth maps in a folder using guided filtering or median filtering with corresponding images in another folder.

    Args:
        depth_folder: Path to the directory containing depth maps.
        color_folder: Path to the directory containing corresponding color images.
        filter_type: "guided" (default) for guided filtering, "median" for median filtering.
        radius: Radius of the filtering window for guided filtering (default: 4).
        epsilon: Regularization parameter for guided filtering (default: 0.0001).
    """

    # Iterate over files in depth folder
    for depth_filename in os.listdir(depth_folder):
        if depth_filename.endswith(".png") or depth_filename.endswith(".jpg"):
            # Construct full paths to depth map and corresponding color image
            base_name, extension = os.path.splitext(depth_filename)
            depth_map_path = os.path.join(depth_folder, depth_filename)
            try:
                color_image_path = os.path.join(color_folder, base_name + ".jpg")
                with open(color_image_path):
                    pass  # Just checking if the file exists
            except FileNotFoundError:
                color_image_path = os.path.join(color_folder, base_name + ".png")

            # Load depth map and corresponding color image
            depth_map = cv2.imread(depth_map_path, cv2.IMREAD_UNCHANGED)
            color_image = cv2.imread(color_image_path)

            # Apply filtering based on filter_type
            if filter_type == "guided":
                filtered_depth_map = guided_filter_depth(color_image, depth_map, radius, epsilon)
            elif filter_type == "median":
                filtered_depth_map = median_filter_depth(depth_map)
            elif filter_type == "gaussian":
                filtered_depth_map = gaussian_filter_depth(depth_map)
            else:
                raise ValueError(f"Invalid filter type: {filter_type}. Choose 'guided' or 'median' or 'gaussian'.")

            # Save filtered depth map
            cv2.imwrite(depth_map_path, filtered_depth_map.astype(numpy.uint16))
            print(f"Processed {depth_filename}")


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Process depth maps in a folder.")
    parser.add_argument("--depth_folder", type=str, help="Path to the folder containing depth maps.")
    parser.add_argument("--color_folder", type=str, help="Path to the folder containing corresponding color images.")
    parser.add_argument("--filter_type", type=str, default="guided", choices=["guided", "median", "gaussian"],
                        help="Type of filter to apply (default: guided).")
    parser.add_argument("--radius", type=int, default=4, help="Radius of the guided filter (default: 4).")
    parser.add_argument("--epsilon", type=float, default=0.0001, help="Regularization parameter epsilon (default: 0.0001).")
    args = parser.parse_args()

    # Check if folders exist
    if not os.path.exists(args.depth_folder):
        raise ValueError(f"Depth folder not found: {args.depth_folder}")
    if not os.path.exists(args.color_folder):
        raise ValueError(f"Color folder not found: {args.color_folder}")

    # Process depth maps with corresponding color images
    process_depth_maps(args.depth_folder, args.color_folder, args.filter_type, args.radius, args.epsilon)
