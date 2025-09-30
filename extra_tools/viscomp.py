import open3d as o3d
import numpy as np
import os
import argparse

def load_estimated_poses(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    poses = []
    i = 0
    while i < len(lines):
        if lines[i].strip().count(' ') == 2:
            i += 1
            pose = []
            for _ in range(4):
                pose.append([float(x) for x in lines[i].strip().split()])
                i += 1
            poses.append(np.array(pose))
        else:
            i += 1

    return poses

def load_ground_truth_poses(folder_path):
    poses = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith('.txt'):
            file_path = os.path.join(folder_path, filename)
            pose = np.loadtxt(file_path)
            poses.append(pose)
    return poses

def adjust_ground_truth_poses(gt_poses):
    first_pose_inv = np.linalg.inv(gt_poses[0])
    adjusted_poses = [first_pose_inv @ pose for pose in gt_poses]
    return adjusted_poses

def draw_camera_trajectory(trajectory, color):
    points = []
    lines = []
    for i, pose in enumerate(trajectory):
        points.append(pose[:3, 3])
        if i > 0:
            lines.append([i - 1, i])

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in lines])
    return line_set

def main(ply_file_path, estimated_poses_path, gt_poses_folder):
    # Load 3D surface as mesh
    tissue_surface = o3d.io.read_triangle_mesh(ply_file_path)
    tissue_surface.compute_vertex_normals()

    # Load estimated poses
    estimated_poses = load_estimated_poses(estimated_poses_path)

    # Load ground truth poses
    ground_truth_poses = load_ground_truth_poses(gt_poses_folder)

    # Adjust ground truth poses
    ground_truth_poses = adjust_ground_truth_poses(ground_truth_poses)

    # Visualize
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(tissue_surface)

    # Draw trajectories
    estimated_trajectory = draw_camera_trajectory(estimated_poses, [1, 0, 0])  # Red for estimated poses
    ground_truth_trajectory = draw_camera_trajectory(ground_truth_poses, [0, 1, 0])  # Green for ground truth poses

    vis.add_geometry(estimated_trajectory)
    vis.add_geometry(ground_truth_trajectory)

    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize estimated and ground truth camera poses over a 3D tissue surface.")
    parser.add_argument("--ply-file", type=str, required=True, help="Path to the .ply file representing the 3D tissue surface.")
    parser.add_argument("--estimated-poses", type=str, required=True, help="Path to the estimated camera poses file (trajectory.txt).")
    parser.add_argument("--gt-poses-folder", type=str, required=True, help="Folder containing the ground truth camera poses files.")

    args = parser.parse_args()

    main(args.ply_file, args.estimated_poses, args.gt_poses_folder)
