import open3d as o3d
import numpy as np
import cv2
from scipy.spatial.distance import euclidean

# Input files
rgb_image_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/scaling_data/000000/000000.png"
depth_map_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/scaling_data/000000/000000.npy"

# Camera intrinsics
fx = 525.0  # Focal length in x
fy = 525.0  # Focal length in y
cx = 319.5  # Principal point in x
cy = 239.5  # Principal point in y

# Load RGB image and depth map
rgb_image = cv2.cvtColor(cv2.imread(rgb_image_path), cv2.COLOR_BGR2RGB)
depth_map = np.load(depth_map_path)

# Ensure depth_map and rgb_image dimensions match
if depth_map.shape[:2] != rgb_image.shape[:2]:
    raise ValueError("Depth map and RGB image dimensions do not match.")

# Create Open3D RGBD image
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    o3d.geometry.Image(rgb_image),
    o3d.geometry.Image(depth_map),
    depth_scale=1.0,  # Adjust scale if depth map is scaled
    depth_trunc=1000.0,  # Max depth in meters
    convert_rgb_to_intensity=False,
)

# Define the camera intrinsic matrix
intrinsic = o3d.camera.PinholeCameraIntrinsic()
intrinsic.set_intrinsics(
    width=rgb_image.shape[1],
    height=rgb_image.shape[0],
    fx=fx,
    fy=fy,
    cx=cx,
    cy=cy,
)

# Generate point cloud
pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_image, intrinsic)

# Function to get the 3D point for a specific 2D pixel
def get_3d_point_from_pixel(pixel, depth_map, fx, fy, cx, cy):
    u, v = pixel
    z = depth_map[v, u]
    if z > 0:  # Valid depth value
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        return np.array([x, y, z])
    else:
        return None

# Specify the 2D pixel coordinates
pixels = [(565, 560), (449, 231)]

# Get the corresponding 3D points
highlight_points = []
for pixel in pixels:
    point = get_3d_point_from_pixel(pixel, depth_map, fx, fy, cx, cy)
    if point is not None:
        print(f"Pixel {pixel} corresponds to 3D point {point}.")
        highlight_points.append(point)
    else:
        print(f"Pixel {pixel} has no corresponding 3D point.")
        
if len(highlight_points) > 1:
    for i in range(len(highlight_points) - 1):
        p1 = highlight_points[i]
        p2 = highlight_points[i + 1]
        distance = euclidean(p1, p2)
        print(f"Euclidean length of the instrument centerline is: {distance:.4f} mm")
else:
    print("Not enough points to compute distances.")


# Function to add spheres at the given 3D points for highlighting
def add_highlight_spheres(pcd, points, radius=0.01, color=[1, 0, 0]):
    """
    Add highlight spheres at specific 3D points in the point cloud.
    """
    geometries = [pcd]
    for point in points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(point)
        sphere.paint_uniform_color(color)  # Highlight in red
        geometries.append(sphere)
    return geometries

# Add spheres for the automatically detected 3D points
geometries = add_highlight_spheres(pcd, highlight_points)

# Store picked points for distance calculation
picked_points = []

# Function to display point coordinates and calculate distances
def process_picked_points(picked_indices):
    """
    Callback function to display the 3D coordinates of picked points
    and calculate distances between every pair of consecutive picks.
    """
    global picked_points
    for idx in picked_indices:
        point = np.asarray(pcd.points)[idx]
        picked_points.append(point)
        print(f"Picked point coordinates: {point}")

        # If two points are chosen, compute the distance
        if len(picked_points) % 2 == 0:
            p1 = picked_points[-2]
            p2 = picked_points[-1]
            distance = euclidean(p1, p2)
            print(f"Distance between {p1} and {p2}: {distance:.4f} mm")

# Visualization with point picking and highlighted points
def custom_visualization(geometries):
    """
    Launches an Open3D visualizer with point-picking functionality.
    """
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window("Interactive Point Cloud Viewer")
    for geometry in geometries:
        vis.add_geometry(geometry)
    vis.run()
    vis.destroy_window()

    # Get picked point indices
    picked_indices = vis.get_picked_points()
    if picked_indices:
        print("Picked Points:")
        process_picked_points(picked_indices)
    else:
        print("No points were picked.")

# Run the visualization
custom_visualization(geometries)
