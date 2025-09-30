import open3d as o3d
import numpy as np

# Function to load the point cloud from a text file
def load_point_cloud(file_path):
    points = []
    colors = []
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("#") or not line.strip():
                continue  # Skip comments and empty lines
            parts = line.split()
            x, y, z = map(float, parts[1:4])  # Extract X, Y, Z
            r, g, b = map(int, parts[4:7])  # Extract R, G, B
            points.append([x, y, z])
            colors.append([r / 255.0, g / 255.0, b / 255.0])  # Normalize RGB to [0, 1]
    
    points = np.array(points)
    colors = np.array(colors)
    return points, colors

# Function to load camera poses from a text file
def load_camera_poses(file_path):
    camera_poses = []
    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("#") or not line.strip():
                continue  # Skip comments and empty lines
            parts = line.split()
            if len(parts) < 10:  # Skip lines without full pose information
                continue
            qw, qx, qy, qz = map(float, parts[1:5])  # Quaternion
            tx, ty, tz = map(float, parts[5:8])  # Translation
            # Convert quaternion to rotation matrix
            q = np.array([qw, qx, qy, qz])
            R = o3d.geometry.get_rotation_matrix_from_quaternion(q)
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = [tx, ty, tz]
            camera_poses.append(T)
    return camera_poses

# Function to create a camera frustum as a pyramid
def create_camera_frustum(pose, scale=0.01):
    # Define the frustum points in the camera coordinate system
    frustum_points = np.array([
        [0, 0, 0],  # Camera position (apex)
        [1, 1, 2],  # Top-right
        [-1, 1, 2],  # Top-left
        [-1, -1, 2],  # Bottom-left
        [1, -1, 2],  # Bottom-right
    ]) * scale

    # Define the edges of the frustum
    edges = [
        (0, 1), (0, 2), (0, 3), (0, 4),  # Lines from the apex to the base
        (1, 2), (2, 3), (3, 4), (4, 1),  # Lines connecting the base
    ]

    # Transform frustum points into world coordinates
    frustum_points = (pose @ np.hstack((frustum_points, np.ones((5, 1)))).T).T[:, :3]

    # Create a line set for the frustum
    frustum = o3d.geometry.LineSet()
    frustum.points = o3d.utility.Vector3dVector(frustum_points)
    frustum.lines = o3d.utility.Vector2iVector(edges)
    frustum.colors = o3d.utility.Vector3dVector([[1, 0, 0]] * len(edges))  # Red lines
    return frustum

# Function to save the point cloud as a .ply file
def save_point_cloud_as_ply(file_path, points, colors):
    # Create Open3D point cloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Save the point cloud as a .ply file
    o3d.io.write_point_cloud(file_path, pcd)
    print(f"Point cloud saved to {file_path}")

# File paths
point_cloud_file = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0/points3D.txt"
camera_pose_file = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0/images.txt"
output_ply_file = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0/point_cloud.ply"

# Load point cloud data
points, colors = load_point_cloud(point_cloud_file)

# Save point cloud as a .ply file
save_point_cloud_as_ply(output_ply_file, points, colors)

# Create Open3D point cloud object
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# Load camera poses
camera_poses = load_camera_poses(camera_pose_file)

# Visualize every nth camera pose to reduce clutter
n = 10

# Create a list of camera frustums
camera_frustums = []
for i, pose in enumerate(camera_poses):
    if i % n == 0:  # Visualize every nth frame
        frustum = create_camera_frustum(pose, scale=0.001)  # Adjust scale as needed
        camera_frustums.append(frustum)

# Visualize point cloud and camera frustums
o3d.visualization.draw_geometries([pcd, *camera_frustums], window_name="Point Cloud and Camera Poses")
