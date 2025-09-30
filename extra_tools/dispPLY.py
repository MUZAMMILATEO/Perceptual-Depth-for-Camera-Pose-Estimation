import open3d as o3d

def display_ply(filename):
  """
  Displays a .ply file using Open3D.

  Args:
    filename: Path to the .ply file.
  """
  try:
    pcd = o3d.io.read_point_cloud(filename)
    o3d.visualization.draw_geometries([pcd])
  except Exception as e:
    print(f"Error reading or displaying the .ply file: {e}")

if __name__ == "__main__":
  ply_filename = "/home/khanm/workfolder/SuGaR/output/vanilla_gs/train/point_cloud/iteration_7000/point_cloud.ply"  # Replace with the actual path
  display_ply(ply_filename)