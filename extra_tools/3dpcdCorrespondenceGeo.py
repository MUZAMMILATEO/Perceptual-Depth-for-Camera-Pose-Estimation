import open3d as o3d
import numpy as np
import cv2
from scipy.spatial.distance import euclidean
import networkx as nx

# Input files
rgb_image_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/scaling_data/000000/000000.png"
depth_map_path = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/scaling_data/000000/000000.npy"

# Camera intrinsics
fx = 525.0
fy = 525.0
cx = 319.5
cy = 239.5

# Load RGB image and depth map
rgb_image = cv2.cvtColor(cv2.imread(rgb_image_path), cv2.COLOR_BGR2RGB)
depth_map = np.load(depth_map_path)

if depth_map.shape[:2] != rgb_image.shape[:2]:
    raise ValueError("Depth map and RGB image dimensions do not match.")

# Create Open3D RGBD image
rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
    o3d.geometry.Image(rgb_image),
    o3d.geometry.Image(depth_map),
    depth_scale=1.0,
    depth_trunc=1000.0,
    convert_rgb_to_intensity=False,
)

# Define camera intrinsics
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

# Create a mesh from the point cloud
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
    pcd, o3d.utility.DoubleVector([0.05, 0.1, 0.2])
)
mesh.compute_vertex_normals()

# Build a graph for geodesic distance calculation
def build_graph_from_mesh(mesh):
    """
    Build a graph from the mesh, where edges represent connections between vertices.
    """
    triangles = np.asarray(mesh.triangles)  # Triangles in the mesh
    vertices = np.asarray(mesh.vertices)   # Vertices in the mesh

    # Create a graph
    graph = nx.Graph()

    # Add edges for each triangle
    for triangle in triangles:
        for i in range(3):
            v1, v2 = triangle[i], triangle[(i + 1) % 3]
            distance = np.linalg.norm(vertices[v1] - vertices[v2])
            graph.add_edge(v1, v2, weight=distance)
    return graph

# Build the graph
mesh_graph = build_graph_from_mesh(mesh)

# Function to compute geodesic distance
def compute_geodesic_distance(graph, idx1, idx2):
    """
    Compute geodesic distance between two vertices on the mesh.
    """
    try:
        # Use Dijkstra's algorithm to find the shortest path
        path_length = nx.shortest_path_length(graph, source=idx1, target=idx2, weight="weight")
        return path_length
    except nx.NetworkXNoPath:
        print(f"No path found between vertices {idx1} and {idx2}.")
        return None

# Visualization with geodesic distance calculation
def custom_visualization_with_geodesic_distance(pcd, mesh, graph):
    """
    Interactive visualization to pick points and compute geodesic distances.
    """
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window("Interactive Point Cloud Viewer")
    vis.add_geometry(pcd)
    vis.add_geometry(mesh)
    vis.run()
    vis.destroy_window()

    # Get picked points
    picked_indices = vis.get_picked_points()
    if len(picked_indices) < 2:
        print("Select at least two points to calculate geodesic distance.")
        return

    print(f"Picked point indices: {picked_indices}")

    # Calculate geodesic distances between consecutive points
    for i in range(len(picked_indices) - 1):
        idx1 = picked_indices[i]
        idx2 = picked_indices[i + 1]
        geodesic_distance = compute_geodesic_distance(graph, idx1, idx2)
        if geodesic_distance is not None:
            print(f"Geodesic distance between Point {idx1} and Point {idx2}: {geodesic_distance:.4f} meters")

# Run the visualization
custom_visualization_with_geodesic_distance(pcd, mesh, mesh_graph)
