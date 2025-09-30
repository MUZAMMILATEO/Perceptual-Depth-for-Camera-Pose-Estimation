import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.ticker import MaxNLocator

def load_intrinsics(filepath):
    """
    Loads the intrinsic matrix from a text file.
    Assumes the file contains 3 lines with 3 numbers each.
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()
    K = np.array([[float(num) for num in line.split()] for line in lines])
    return K

def load_camera_poses(filepath):
    """
    Loads camera poses from a trajectory file with the following structure:
      - A header line with three numbers (e.g. "0 0 1"), where the third number is the 1-indexed image number.
      - Followed by 4 lines, each with 4 floats, representing the 4x4 pose matrix.
      
    Returns:
      A dictionary mapping image index (0-indexed) to its 4x4 pose matrix.
    """
    poses = {}
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        # Skip any empty lines
        if lines[i].strip() == "":
            i += 1
            continue
        
        # Read header line and extract the image index from the third number (1-indexed)
        header_tokens = lines[i].strip().split()
        if len(header_tokens) < 3:
            i += 1
            continue
        image_index = int(header_tokens[2]) - 1
        i += 1
        
        # Read the next 4 lines for the 4x4 pose matrix
        pose_matrix = []
        for _ in range(4):
            # Skip any empty lines
            while i < len(lines) and lines[i].strip() == "":
                i += 1
            if i >= len(lines):
                break
            row = [float(x) for x in lines[i].strip().split()]
            pose_matrix.append(row)
            i += 1
        
        if len(pose_matrix) == 4:
            pose_matrix = np.array(pose_matrix)
            poses[image_index] = pose_matrix
    return poses

def pixel_to_3d(u, v, depth, K):
    """
    Converts a single pixel (u,v) with its depth value into a 3D point in the camera frame.
    """
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    X = (u - cx) * depth / fx
    Y = (v - cy) * depth / fy
    Z = depth
    return np.array([X, Y, Z])

def get_correspondences(image1, image2, depth1, depth2, K, pose1, pose2):
    """
    Detects ORB features in the two images, matches them, and projects the 
    matched 2D pixels into 3D (in world coordinates using the provided poses).

    Returns:
      - pts1_3d: N x 3 array of 3D points from image1 (in world coordinates)
      - pts2_3d: N x 3 array of corresponding 3D points from image2 (in world coordinates)
      - displacements: N array with the Euclidean distance between each pair of points.
    """
    # Detect features and compute descriptors using ORB
    orb = cv2.ORB_create(120)
    kp1, des1 = orb.detectAndCompute(image1, None)
    kp2, des2 = orb.detectAndCompute(image2, None)
    
    # Use BFMatcher with Hamming distance and crossCheck for robust matching
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    
    pts1_3d = []
    pts2_3d = []
    displacements = []
    
    # Loop through each match and project the corresponding pixels to 3D
    for m in matches:
        # Get pixel coordinates (floating point) from keypoints
        u1, v1 = kp1[m.queryIdx].pt
        u2, v2 = kp2[m.trainIdx].pt
        
        # Convert to integer indices for accessing the depth maps
        u1_int, v1_int = int(round(u1)), int(round(v1))
        u2_int, v2_int = int(round(u2)), int(round(v2))
        
        # Validate that the pixel is within the depth map bounds
        if (u1_int < 0 or u1_int >= depth1.shape[1] or 
            v1_int < 0 or v1_int >= depth1.shape[0] or
            u2_int < 0 or u2_int >= depth2.shape[1] or 
            v2_int < 0 or v2_int >= depth2.shape[0]):
            continue
        
        d1 = depth1[v1_int, u1_int]
        d2 = depth2[v2_int, u2_int]
        
        # Ensure both depth values are valid (non-zero)
        if d1 <= 0 or d2 <= 0:
            continue
        
        # Convert pixel (with depth) to 3D point in camera coordinate frame
        p1 = pixel_to_3d(u1, v1, d1, K)
        p2 = pixel_to_3d(u2, v2, d2, K)
        
        # Convert to homogeneous coordinates for transformation
        p1_h = np.append(p1, 1.0)
        p2_h = np.append(p2, 1.0)
        
        # Transform the points to the world coordinate frame using the camera poses
        p1_world = pose1 @ p1_h
        p2_world = pose2 @ p2_h
        
        pts1_3d.append(p1_world[:3])
        pts2_3d.append(p2_world[:3])
        
        # Compute the displacement (Euclidean distance) between the points
        displacement = np.linalg.norm(p2_world[:3] - p1_world[:3])
        displacements.append(displacement)
    
    pts1_3d = np.array(pts1_3d)
    pts2_3d = np.array(pts2_3d)
    displacements = np.array(displacements)
    
    return pts1_3d, pts2_3d, displacements

def plot_bar_graph(displacements):
    """
    Draws a bar graph where each bar represents the displacement magnitude of a correspondence.
    """
    mean_disp = np.mean(displacements)
    median_disp = np.median(displacements)
    plt.figure()
    plt.bar(range(len(displacements)), displacements)
    # Add horizontal mean line
    plt.axhline(y=mean_disp, color='red', linestyle='--', linewidth=2, label=f'Mean = {mean_disp:.3f}')
    
    # Add horizontal median line
    plt.axhline(y=median_disp, color='green', linestyle='-.', linewidth=2, label=f'Median = {median_disp:.3f}')
    
    plt.xlabel("Correspondence Index", fontsize=18, fontweight='bold')
    plt.ylabel("Displacement Magnitude", fontsize=18, fontweight='bold')
    plt.title("Displacement Magnitudes of Correspondences", fontsize=18, fontweight='bold')
    plt.xticks(
        fontsize=12,
        fontweight='bold'
    )
    plt.yticks(
        fontsize=12,
        fontweight='bold'
    )
    
    # Increase y-axis limit slightly for visual clearance
    max_disp = np.max(displacements)
    y_max_extended = max_disp * 1.15  # 15% taller
    plt.ylim(top=y_max_extended)
    
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_point_clouds_with_correspondences(pts1, pts2):
    """
    Displays a 3D scatter plot of the two point clouds with lines connecting
    corresponding points. The points are centered and then normalized by dividing 
    by the maximum distance from the center.
    """
    # Combine points from both clouds
    all_points = np.vstack((pts1, pts2))
    # Center the points
    center = np.mean(all_points, axis=0)
    pts1_centered = pts1 - center
    pts2_centered = pts2 - center
    all_points_centered = all_points - center
    
    # Compute maximum distance from the center among all points
    max_distance = np.linalg.norm(all_points_centered, axis=1).max()
    
    # Normalize the centered points
    pts1_norm = pts1_centered / max_distance
    pts2_norm = pts2_centered / max_distance
    
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    ax.scatter(pts1_norm[:, 0], pts1_norm[:, 1], pts1_norm[:, 2], c='r', label='Point Cloud 1')
    ax.scatter(pts2_norm[:, 0], pts2_norm[:, 1], pts2_norm[:, 2], c='b', label='Point Cloud 2')
    
    for p1, p2 in zip(pts1_norm, pts2_norm):
        xs = [p1[0], p2[0]]
        ys = [p1[1], p2[1]]
        zs = [p1[2], p2[2]]
        ax.plot(xs, ys, zs, c='g', linewidth=1)
        
    # Limit number of ticks on each axis
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
    
    ax.set_title("Normalized Point Clouds with Correspondences")
    ax.legend()
    plt.show()


def get_index_from_filename(filename):
    """
    Extracts the integer index from a filename.
    E.g., '000001.jpg' -> 1.
    """
    base = os.path.basename(filename)
    idx_str = os.path.splitext(base)[0]
    return int(idx_str)

def main():
    # File paths (update these paths as needed for your dataset)
    intrinsic_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/intrinsics.txt"
    poses_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/map/VF/trajectory.txt"
    
    file1 = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/000000.png"
    file2 = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/color/000001.png"
    
    depth1_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/depth/000000.npy"
    depth2_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/depth/000001.npy"
    
    # Load the intrinsic matrix and camera poses
    K = load_intrinsics(intrinsic_path)
    poses_dict = load_camera_poses(poses_path)
    
    # Get image indices from filenames and extract the corresponding poses
    idx1 = get_index_from_filename(file1)
    idx2 = get_index_from_filename(file2)
    if idx1 not in poses_dict or idx2 not in poses_dict:
        print("Could not find poses for the provided image indices!")
        return
    pose1 = poses_dict[idx1]
    pose2 = poses_dict[idx2]
    
    # Load color images and depth maps
    image1 = cv2.imread(file1)
    image2 = cv2.imread(file2)
    if image1 is None or image2 is None:
        print("Error loading images!")
        return
    
    # Convert color images to grayscale for feature detection
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    
    depth1 = np.load(depth1_path)
    depth2 = np.load(depth2_path)
    
    # Compute the 3D correspondences between the two images
    pts1_3d, pts2_3d, displacements = get_correspondences(gray1, gray2, depth1, depth2, K, pose1, pose2)
    print(f"Found {len(displacements)} valid correspondences.")
    
    # Visualize the displacement magnitudes with a bar graph
    plot_bar_graph(displacements)
    
    # Visualize the point clouds and draw lines connecting corresponding points
    if pts1_3d.shape[0] > 0:
        plot_point_clouds_with_correspondences(pts1_3d, pts2_3d)
    else:
        print("No valid 3D correspondences to visualize.")

if __name__ == "__main__":
    main()
