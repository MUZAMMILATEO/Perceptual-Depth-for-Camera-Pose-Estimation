import open3d as o3d
import numpy as np

def stl_to_ply_with_fixed_center(stl_file, ply_file, num_points=100000, scale_factor=1000.0, fixed_center=np.array([0.0, 0.0, 0.0])):
    # Load the STL file
    mesh = o3d.io.read_triangle_mesh(stl_file)

    # Sample points from the mesh surface
    pcd = mesh.sample_points_poisson_disk(number_of_points=num_points)
    
    # Instead of scaling around the point cloud's center,
    # we provide a fixed absolute point as the center.
    pcd.scale(scale_factor, center=fixed_center)

    # Save the point cloud as a PLY file
    o3d.io.write_point_cloud(ply_file, pcd)
    print(f"Converted STL to PLY with fixed center scaling and saved to {ply_file}")

# Example usage: adjust the file paths and parameters as needed.
stl_file = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track002/stl3/kyoto_CT.stl"  # Replace with your STL file path
ply_file = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track002/stl3/kyoto_CT.ply"  # Replace with desired output path

# Here, scale_factor is 1000.0, and scaling is done relative to the fixed point [0,0,0]
stl_to_ply_with_fixed_center(stl_file, ply_file, num_points=100000, scale_factor=0.001, fixed_center=np.array([0.0, 0.0, 0.0]))
