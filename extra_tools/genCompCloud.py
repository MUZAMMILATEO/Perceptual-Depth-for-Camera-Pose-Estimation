import argparse
import numpy as np
import cv2
import os

def load_intrinsics(intrinsic_file):
    """
    Load a 3x3 intrinsic matrix from a text file.
    """
    K = np.loadtxt(intrinsic_file)
    return K

def load_camera_pose(pose_file, image_index):
    """
    Load the 4x4 camera pose matrix corresponding to a given image index
    from the pose file. The pose file is assumed to be structured with a header
    line of three numbers (e.g. "15 15 16") followed by four lines containing
    the 4x4 matrix.
    """
    with open(pose_file, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        tokens = line.split()
        # Expect a header line with 3 tokens
        if len(tokens) == 3:
            try:
                idx = int(tokens[0])
            except ValueError:
                i += 1
                continue
            if idx == image_index:
                # Ensure there are 4 lines following the header for the matrix
                if i + 4 >= len(lines):
                    print("Error: Incomplete pose matrix for image index", image_index)
                    return None
                matrix_lines = lines[i+1:i+5]
                matrix = []
                for mat_line in matrix_lines:
                    matrix.append([float(val) for val in mat_line.split()])
                matrix = np.array(matrix)
                return matrix
            else:
                # Skip this block (header + 4 lines)
                i += 5
        else:
            i += 1
    return None

def generate_point_cloud(depth, rgb, K):
    """
    Generate a point cloud from a depth map and RGB image using the intrinsic matrix.
    
    depth: 2D numpy array with depth values (in meters).
    rgb: RGB image as a numpy array.
    K: 3x3 intrinsic matrix.
    
    Returns:
      points: Nx3 array of 3D point coordinates in camera coordinate system.
      colors: Nx3 array of corresponding RGB colors.
    """
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    height, width = depth.shape
    u_coord = np.arange(width)
    v_coord = np.arange(height)
    u, v = np.meshgrid(u_coord, v_coord)
    
    u = u.flatten()
    v = v.flatten()
    d = depth.flatten()
    
    # Filter out invalid depth values (assuming 0 means no depth)
    valid = d > 0
    u = u[valid]
    v = v[valid]
    d = d[valid]
    
    # Back-project pixels to 3D (in camera coordinate system)
    x = (u - cx) * d / fx
    y = (v - cy) * d / fy
    z = d
    points = np.vstack((x, y, z)).T
    
    # Get corresponding colors (note: OpenCV loads images in BGR format)
    colors = rgb[v, u, :]
    return points, colors

def save_ply(filename, points, colors):
    """
    Save a point cloud to a PLY file.
    
    filename: output file path.
    points: Nx3 numpy array of 3D point coordinates.
    colors: Nx3 numpy array of corresponding RGB colors.
    """
    num_points = points.shape[0]
    with open(filename, 'w') as f:
        # Write header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write("element vertex {}\n".format(num_points))
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        # Write each point and its color (convert from BGR to RGB)
        for point, color in zip(points, colors):
            r, g, b = int(color[2]), int(color[1]), int(color[0])
            f.write("{:.4f} {:.4f} {:.4f} {} {} {}\n".format(point[0], point[1], point[2], r, g, b))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Generate point cloud PLY files from RGB images, their depth maps, intrinsic matrix, and camera poses.')
    parser.add_argument('--img_folder', type=str, required=True,
                        help='Path to the folder containing the RGB images')
    parser.add_argument('--depth_folder', type=str, required=True,
                        help='Path to the folder containing the depth maps (.npy files)')
    parser.add_argument('--intrinsics', type=str, required=True,
                        help='Path to the intrinsic matrix file (text file with a 3x3 matrix)')
    parser.add_argument('--pose_file', type=str, required=True,
                        help='Path to the camera pose file')
    parser.add_argument('--output_folder', type=str, required=True,
                        help='Folder where the output PLY files will be saved')
    
    args = parser.parse_args()
    
    # Get a sorted list of image files (ignoring hidden files).
    img_files = sorted([f for f in os.listdir(args.img_folder)
                        if not f.startswith('.') and (f.endswith('.png') or f.endswith('.jpg'))])
    
    # Ensure the output folder exists.
    if not os.path.exists(args.output_folder):
        os.makedirs(args.output_folder)
    
    # Load the intrinsic matrix (assumed to be the same for all images).
    K = load_intrinsics(args.intrinsics)
    
    # Process each image file.
    for img_filename in img_files:
        print("Processing image:", img_filename)
        # Build full paths for the RGB image and its corresponding depth map.
        img_path = os.path.join(args.img_folder, img_filename)
        depth_name = os.path.splitext(img_filename)[0] + '.npy'
        depth_path = os.path.join(args.depth_folder, depth_name)
        
        # Check if the depth map exists.
        if not os.path.exists(depth_path):
            print("Warning: Depth map file not found for", img_filename)
            continue
        
        # Read the RGB image.
        rgb = cv2.imread(img_path)
        if rgb is None:
            print("Error: Unable to load image at", img_path)
            continue
        
        # Load the depth map (assumed to be saved as a .npy file).
        depth = np.load(depth_path)
        # Scale depth values by a factor of 1000 (e.g., convert mm to meters)
        depth = depth.astype(np.float32) / 1000.0
        
        # Extract image index from the image name (e.g., "000004.png" -> 4).
        try:
            image_index = int(os.path.splitext(img_filename)[0])
        except ValueError:
            print("Error: Could not extract image index from", img_filename)
            continue
        
        # Load the corresponding camera pose.
        pose_matrix = load_camera_pose(args.pose_file, image_index)
        if pose_matrix is None:
            print("Error: Camera pose for image index {} not found in pose file.".format(image_index))
            continue
        
        # Compute the inverse of the camera pose matrix.
        inv_pose_matrix = np.linalg.inv(pose_matrix)
        
        # Generate the point cloud in camera coordinates.
        points, colors = generate_point_cloud(depth, rgb, K)
        
        # Convert points to homogeneous coordinates.
        num_points = points.shape[0]
        points_hom = np.hstack([points, np.ones((num_points, 1))])
        
        # Transform points from camera coordinates to world coordinates using the inverse pose matrix.
        points_world_hom = (inv_pose_matrix @ points_hom.T).T
        points_world = points_world_hom[:, :3] / points_world_hom[:, 3][:, np.newaxis]
        
        # Build the output filename using the image base name.
        output_filename = os.path.splitext(img_filename)[0] + '.ply'
        output_path = os.path.join(args.output_folder, output_filename)
        
        # Save the point cloud as a PLY file.
        save_ply(output_path, points_world, colors)
        
        print("Point cloud saved to:", output_path)
