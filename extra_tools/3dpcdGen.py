import open3d as o3d
import numpy as np
import cv2

# Load the RGB image and depth map
rgb_image_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/scaling_data/000000/000000.png"  # Replace with your RGB image file path
depth_map_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/scaling_data/000000/000000.npy"  # Replace with your depth map file path

rgb_image = cv2.imread(rgb_image_path)
rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)  # Convert to RGB

depth_map = np.load(depth_map_path)  # Load the depth map

# Camera intrinsic parameters
f_x = 750.0  # Replace with your camera's focal length in x
f_y = 750.0  # Replace with your camera's focal length in y
c_x = 320.0  # Replace with your camera's principal point in x
c_y = 240.0  # Replace with your camera's principal point in y

# Get the image dimensions
height, width = depth_map.shape

# Create an Open3D intrinsic camera object
intrinsic = o3d.camera.PinholeCameraIntrinsic()
intrinsic.set_intrinsics(width, height, f_x, f_y, c_x, c_y)

# Create an RGBD image for Open3D
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    color=o3d.geometry.Image(rgb_image),
    depth=o3d.geometry.Image(depth_map),
    convert_rgb_to_intensity=False
)

# Generate the 3D point cloud
point_cloud = o3d.geometry.PointCloud.create_from_rgbd_image(
    rgbd_image,
    intrinsic
)

# Flip the point cloud to match the Open3D coordinate system
point_cloud.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])

# Visualize the point cloud
o3d.visualization.draw_geometries([point_cloud])

# Optionally save the point cloud to a file
output_path = "output_point_cloud.ply"  # Replace with your desired output path
o3d.io.write_point_cloud(output_path, point_cloud)

print(f"Point cloud saved to {output_path}")
