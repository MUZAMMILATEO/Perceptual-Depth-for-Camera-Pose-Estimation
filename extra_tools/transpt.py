import open3d as o3d
import numpy as np
import os
import random

def convert_mesh_to_pointcloud(mesh, folder_path):
    # Sample points from the mesh to create a point cloud
    point_cloud = mesh.sample_points_poisson_disk(number_of_points=100000)
    pointcloud_name = "pt1.ply"
    pointcloud_path = os.path.join(folder_path, pointcloud_name)
    o3d.io.write_point_cloud(pointcloud_path, point_cloud)
    print(f"Converted mesh to point cloud and saved as '{pointcloud_name}' in '{folder_path}'")
    return pointcloud_path

def apply_random_transformation(pcd):
    # Generate random translation
    translation = np.random.uniform(-0.1, 0.1, size=(3,))

    # Generate random rotation matrix (random axis and angle)
    axis = np.random.uniform(-1, 1, size=(3,))
    axis /= np.linalg.norm(axis)  # Normalize the axis
    angle = np.random.uniform(0, np.pi)  # Random rotation angle
    rotation = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)

    # Generate random scaling factor
    scale = np.random.uniform(0.8, 1.2)

    # Apply transformation (scaling, rotation, translation)
    pcd.scale(scale, center=pcd.get_center())
    pcd.rotate(rotation, center=pcd.get_center())
    pcd.translate(translation)

    return pcd

def add_noise(pcd, noise_std=0.00):
    points = np.asarray(pcd.points)
    noise = np.random.normal(0, noise_std, points.shape)
    noisy_points = points + noise
    pcd.points = o3d.utility.Vector3dVector(noisy_points)
    return pcd

def transform_and_save_pointcloud(file_path):
    # Determine folder path from the file path
    folder_path = os.path.dirname(file_path)

    # Check if the input file is a point cloud or a mesh
    try:
        pcd = o3d.io.read_point_cloud(file_path)
        if len(np.asarray(pcd.points)) == 0:
            print("Input file is not a point cloud, trying to read as a mesh...")
            mesh = o3d.io.read_triangle_mesh(file_path)
            if mesh.is_empty():
                print("Error: Unable to read the file as either point cloud or mesh.")
                return
            # Convert mesh to point cloud and save as pt1.ply
            pt1_path = convert_mesh_to_pointcloud(mesh, folder_path)
            pcd = o3d.io.read_point_cloud(pt1_path)
        else:
            # If input is a point cloud, save it as pt1.ply directly
            pt1_path = os.path.join(folder_path, "pt1.ply")
            o3d.io.write_point_cloud(pt1_path, pcd)
            print(f"Input point cloud saved as 'pt1.ply' in '{folder_path}'")
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    print(f"Loaded point cloud from '{pt1_path}'")

    # Apply random transformation
    transformed_pcd = apply_random_transformation(pcd)

    # Add noise to the point cloud
    noisy_pcd = add_noise(transformed_pcd)

    # Save the transformed and noisy point cloud as pt2.ply
    new_file_name = "pt2.ply"
    new_file_path = os.path.join(folder_path, new_file_name)
    o3d.io.write_point_cloud(new_file_path, noisy_pcd)
    print(f"Saved transformed point cloud as '{new_file_name}' in the same folder.")

# Example usage
file_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track002/map/VF/mesh.ply"  # Replace with your file path
transform_and_save_pointcloud(file_path)
