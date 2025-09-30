import open3d as o3d
import numpy as np

# Load the mesh file
mesh_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track19/map/Sample_03/mesh.ply"
mesh = o3d.io.read_triangle_mesh(mesh_path)

# Sample points from the mesh to create a point cloud
pcd = mesh.sample_points_poisson_disk(number_of_points=100000)  # Increase the number of points

# Estimate normals for the point cloud
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=50))

# Perform Poisson surface reconstruction
poisson_mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=12)

# Optional: Remove low-density vertices to clean up the mesh
vertices_to_remove = densities < np.quantile(densities, 0.05)
poisson_mesh.remove_vertices_by_mask(vertices_to_remove)

# Save and visualize the cleaned mesh
o3d.io.write_triangle_mesh("/home/khanm/workfolder/Muzammil_SLAM/output/track19/map/Sample_03/cleaned_poisson_mesh.ply", poisson_mesh)
o3d.visualization.draw_geometries([poisson_mesh], mesh_show_back_face=True)

# Ball Pivoting Algorithm (BPA) as an alternative method
radii = [0.005, 0.01, 0.02, 0.04]
bpa_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
    pcd, o3d.utility.DoubleVector(radii))

# Save and visualize the BPA mesh
o3d.io.write_triangle_mesh("bpa_mesh.ply", bpa_mesh)
o3d.visualization.draw_geometries([bpa_mesh], mesh_show_back_face=True)
