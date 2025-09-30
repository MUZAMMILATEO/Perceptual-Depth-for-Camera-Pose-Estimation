import open3d as o3d
import argparse

def display_colored_point_cloud(ply_file):
    # Load the point cloud from the PLY file
    pcd = o3d.io.read_point_cloud(ply_file)

    if pcd.is_empty():
        print("Error: The point cloud is empty or could not be loaded.")
        return

    # Ensure the point cloud has colors
    if not pcd.has_colors():
        print("Warning: No color information found in the point cloud.")

    # Visualize the point cloud
    o3d.visualization.draw_geometries([pcd], window_name="Point Cloud Viewer",
                                      point_show_normal=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Display a colored PLY point cloud using Open3D.")
    parser.add_argument("ply_file", type=str, help="Path to the PLY file")
    args = parser.parse_args()

    display_colored_point_cloud(args.ply_file)
