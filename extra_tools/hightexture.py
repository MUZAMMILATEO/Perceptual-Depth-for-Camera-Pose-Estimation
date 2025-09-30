import os
import numpy as np
import open3d as o3d
import argparse
from scipy.spatial.transform import Rotation as R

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

def adjust_ground_truth_poses(gt_poses, scale_factor=1.0):
    for pose in gt_poses:
        pose[:3, 3] /= scale_factor

    first_pose_inv = np.linalg.inv(gt_poses[0])
    adjusted_poses = [first_pose_inv @ pose for pose in gt_poses]

    return adjusted_poses

def adjust_poses(poses, scale_factor):
    for pose in poses:
        pose[:3, 3] /= scale_factor
    return poses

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

def rotate_ground_truth_poses(poses, theta_degrees):
    theta = np.radians(theta_degrees)
    rotation_matrix = np.array([
        [np.cos(theta), -np.sin(theta), 0, 0],
        [np.sin(theta), np.cos(theta), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])
    rotated_poses = [rotation_matrix @ pose for pose in poses]
    return rotated_poses

def compute_errors(estimated_poses, ground_truth_poses):
    rot_errors = []
    trans_errors = []

    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        est_rot = R.from_matrix(est_pose[:3, :3])
        gt_rot = R.from_matrix(gt_pose[:3, :3])
        
        rot_error = est_rot.inv() * gt_rot
        rot_errors.append(rot_error.magnitude())

        trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        trans_errors.append(trans_error)

    avg_rot_error = np.mean(rot_errors)
    avg_trans_error = np.mean(trans_errors)
    avg_total_error = np.mean([np.linalg.norm([r, t]) for r, t in zip(rot_errors, trans_errors)])

    var_rot_error = np.var(rot_errors)
    var_trans_error = np.var(trans_errors)
    var_total_error = np.var([np.linalg.norm([r, t]) for r, t in zip(rot_errors, trans_errors)])

    return avg_rot_error, avg_trans_error, avg_total_error, var_rot_error, var_trans_error, var_total_error

def compute_additional_metrics(estimated_poses, ground_truth_poses):
    errors = []
    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        errors.append(error)
    
    ATE = np.sqrt(np.mean(np.array(errors) ** 2))
    abs_rel = np.mean(np.abs(errors))
    sq_rel = np.mean(np.square(errors))
    rmse = np.sqrt(np.mean(np.square(errors)))
    rmse_log = np.sqrt(np.mean(np.square(np.log1p(errors))))

    var_ATE = np.var(np.array(errors) ** 2)
    var_abs_rel = np.var(np.abs(errors))
    var_sq_rel = np.var(np.square(errors))
    var_rmse = np.var(np.square(errors))
    var_rmse_log = np.var(np.square(np.log1p(errors)))

    return ATE, abs_rel, sq_rel, rmse, rmse_log, var_ATE, var_abs_rel, var_sq_rel, var_rmse, var_rmse_log

def compute_final_pose_distance(est_pose, gt_pose):
    trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
    
    est_rot = R.from_matrix(est_pose[:3, :3])
    gt_rot = R.from_matrix(gt_pose[:3, :3])
    rot_error = est_rot.inv() * gt_rot
    rot_error_magnitude = rot_error.magnitude()
    
    total_error = np.linalg.norm([trans_error, rot_error_magnitude])
    
    return trans_error, rot_error_magnitude, total_error

def compute_relative_pose_error(estimated_poses, ground_truth_poses):
    n = len(estimated_poses)
    total_errors = []

    for delta in range(1, n):
        trans_errors = []

        for i in range(n - delta):
            est_pose_i = estimated_poses[i]
            est_pose_j = estimated_poses[i + delta]
            gt_pose_i = ground_truth_poses[i]
            gt_pose_j = ground_truth_poses[i + delta]

            # Relative pose between i and i+delta for estimated poses
            est_rel_pose = np.linalg.inv(est_pose_i) @ est_pose_j

            # Relative pose between i and i+delta for ground truth poses
            gt_rel_pose = np.linalg.inv(gt_pose_i) @ gt_pose_j

            # Translational error
            trans_error = np.linalg.norm(est_rel_pose[:3, 3] - gt_rel_pose[:3, 3])
            trans_errors.append(trans_error)

        # Compute mean of translational errors for this delta
        mean_trans_error = np.mean(trans_errors)
        total_errors.append(mean_trans_error)

    # Compute overall mean of all mean translational errors
    rpe = np.mean(total_errors)
    rpe_var = np.var(total_errors)
    
    return rpe, rpe_var

def load_and_visualize_surface(ply_file_path, estimated_poses_path, gt_poses_folder, theta):
    # Load 3D surface as mesh
    tissue_surface = o3d.io.read_triangle_mesh(ply_file_path)
    tissue_surface.compute_vertex_normals()

    # Load estimated poses
    estimated_poses = load_estimated_poses(estimated_poses_path)

    # Load ground truth poses
    ground_truth_poses = load_ground_truth_poses(gt_poses_folder)

    # Adjust ground truth poses with scaling factor and shift to identity
    scale_factor_gt = 1100.0
    ground_truth_poses = adjust_ground_truth_poses(ground_truth_poses, scale_factor_gt)

    # Rotate ground truth poses
    ground_truth_poses = rotate_ground_truth_poses(ground_truth_poses, theta)

    # Adjust estimated poses with scaling factor
    scale_factor_est = 1.0  # Adjust this factor as needed
    estimated_poses = adjust_poses(estimated_poses, scale_factor_est)

    # Adjust scale factor for translation to minimize gap
    translation_scale_factor = 1.0
    for pose in estimated_poses:
        pose[:3, 3] /= translation_scale_factor
    for pose in ground_truth_poses:
        pose[:3, 3] /= translation_scale_factor

    # Aligning coordinate systems by rotating the point cloud
    rotation_matrix = np.eye(4)
    rotation_matrix[1, 1] = -1
    rotation_matrix[2, 2] = -1
    tissue_surface.transform(rotation_matrix)

    # Compute and print average errors and their variances
    avg_rot_error, avg_trans_error, avg_total_error, var_rot_error, var_trans_error, var_total_error = compute_errors(estimated_poses, ground_truth_poses)
    print(f"Average Rotation Error: {avg_rot_error}, Variance: {var_rot_error}")
    print(f"Average Translation Error: {avg_trans_error}, Variance: {var_trans_error}")
    print(f"Average Total Error: {avg_total_error}, Variance: {var_total_error}")

    # Compute and print additional metrics and their variances
    ATE, abs_rel, sq_rel, rmse, rmse_log, var_ATE, var_abs_rel, var_sq_rel, var_rmse, var_rmse_log = compute_additional_metrics(estimated_poses, ground_truth_poses)
    print(f"Absolute Trajectory Error (ATE): {ATE}, Variance: {var_ATE}")
    print(f"Absolute Relative Error (Abs Rel): {abs_rel}, Variance: {var_abs_rel}")
    print(f"Square Relative Error (Sq Rel): {sq_rel}, Variance: {var_sq_rel}")
    print(f"Root Mean Squared Error (RMSE): {rmse}, Variance: {var_rmse}")
    print(f"RMSE (log): {rmse_log}, Variance: {var_rmse_log}")

    # Compute and print the final pose distance
    final_trans_error, final_rot_error, final_total_error = compute_final_pose_distance(estimated_poses[-1], ground_truth_poses[-1])
    print(f"Final Pose Translation Error: {final_trans_error}")
    print(f"Final Pose Rotation Error: {final_rot_error}")
    print(f"Final Pose Total Error: {final_total_error}")

    # Compute and print relative pose error (RPE)
    rpe, rpe_var = compute_relative_pose_error(estimated_poses, ground_truth_poses)
    print(f"Relative Pose Error (RPE): {rpe}")
    print(f"Relative Pose Error Variance (RPE_Var): {rpe_var}")

    # Visualize
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(tissue_surface)

    # Draw trajectories
    estimated_trajectory = draw_camera_trajectory(estimated_poses, [1, 0, 0])  # Red for estimated poses
    ground_truth_trajectory = draw_camera_trajectory(ground_truth_poses, [0, 1, 0])  # Green for ground truth poses

    vis.add_geometry(estimated_trajectory)
    vis.add_geometry(ground_truth_trajectory)

    # Set rendering options
    opt = vis.get_render_option()
    opt.background_color = np.asarray([0.0, 0.0, 0.0])
    opt.point_size = 2.0
    opt.line_width = 10.0
    opt.light_on = True
    opt.mesh_show_back_face = True  # Show the back face of the mesh
    opt.mesh_show_wireframe = False  # Do not show the wireframe
    opt.mesh_show_texture = True  # Ensure textures are displayed

    # Adjust lighting to improve texture clarity
    vis.get_render_option().light_on = True
    vis.get_render_option().mesh_show_back_face = True
    vis.get_render_option().point_size = 2.0
    vis.get_render_option().line_width = 2.0
    vis.get_render_option().background_color = np.array([0.1, 0.1, 0.1])  # Slightly lighter background

    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize estimated and ground truth camera poses over a 3D tissue surface.")
    parser.add_argument("--ply-file", type=str, required=True, help="Path to the .ply file representing the 3D tissue surface.")
    parser.add_argument("--estimated-poses", type=str, required=True, help="Path to the estimated camera poses file (trajectory.txt).")
    parser.add_argument("--gt-poses-folder", type=str, required=True, help="Folder containing the ground truth camera poses files.")
    parser.add_argument("--theta", type=float, required=True, help="Rotation angle in degrees for the ground truth poses.")

    args = parser.parse_args()

    load_and_visualize_surface(args.ply_file, args.estimated_poses, args.gt_poses_folder, args.theta)
