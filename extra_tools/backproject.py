import numpy as np
import open3d as o3d
import cv2
import glob

# Load 3D surface
mesh = o3d.io.read_triangle_mesh("/home/khanm/workfolder/Muzammil_SLAM/output/track2/map/VF_UN/mesh.ply")
mesh.compute_vertex_normals()

# Extract vertices from the mesh
vertices = np.asarray(mesh.vertices)

# Load camera poses from the text file
def load_camera_poses(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    poses = []
    for i in range(0, len(lines), 5):
        pose = np.array([[float(val) for val in lines[i + 1].split()],
                         [float(val) for val in lines[i + 2].split()],
                         [float(val) for val in lines[i + 3].split()],
                         [float(val) for val in lines[i + 4].split()]])
        poses.append(pose)
    return poses

camera_poses = load_camera_poses("/home/khanm/workfolder/Muzammil_SLAM/output/track2/map/VF_UN/trajectory.txt")

# Load calibration parameters (assuming they are given or known)
# Replace fx, fy, cx, cy with actual calibration parameters
fx, fy, cx, cy = 300.903625, 300.903625, 75.208288, 75.735811  # Example values
intrinsic_matrix = np.array([[fx, 0, cx],
                             [0, fy, cy],
                             [0, 0, 1]])

# Load ground truth color images
image_paths = sorted(glob.glob("/home/khanm/workfolder/Muzammil_SLAM/output/track2/color/*.png"))
images = [cv2.imread(img_path) for img_path in image_paths]

# Function to project 3D points to 2D
def project_points(points, intrinsic_matrix, extrinsic_matrix):
    points = np.hstack((points, np.ones((points.shape[0], 1))))
    projected_points = intrinsic_matrix @ extrinsic_matrix @ points.T
    projected_points = projected_points[:2] / projected_points[2]
    return projected_points.T

# Project the 3D surface onto each 2D image
for i, (image, pose) in enumerate(zip(images, camera_poses)):
    height, width, _ = image.shape
    
    # Extract the rotation (3x3) and translation (3x1) components from the pose
    rotation = pose[:3, :3]
    translation = pose[:3, 3:]
    extrinsic_matrix = np.hstack((rotation, translation))
    
    # Project the vertices onto the image plane
    projected_points = project_points(vertices, intrinsic_matrix, extrinsic_matrix)
    
    # Draw the projected points on the image
    for point in projected_points:
        u, v = int(point[0]), int(point[1])
        if 0 <= u < width and 0 <= v < height:
            cv2.circle(image, (u, v), 1, (0, 255, 0), -1)
    
    # Save or display the image
    # cv2.imshow(f'Projected Image {i}', image)
    # cv2.waitKey(0)
    # Optionally save the image
    cv2.imwrite(f'/home/khanm/workfolder/Muzammil_SLAM/output/track2/proj_color/proj_color_{i}.png', image)

cv2.destroyAllWindows()
