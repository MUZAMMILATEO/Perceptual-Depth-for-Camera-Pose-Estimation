import os
import cv2
import numpy as np
import random
import open3d as o3d
import argparse
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker  # Make sure this import is present
from scipy.ndimage import gaussian_filter1d

# ===============================================================
# All your existing functions (error stats, plotting, etc.)
# ===============================================================

def compute_approximate_surface_diameter(mesh, sample_size=1000):
    """
    Approximate the diameter of a 3D surface mesh by computing the maximum distance between a random sample of points.
    :param mesh: The input 3D surface mesh (open3d.geometry.TriangleMesh).
    :param sample_size: The number of vertices to sample from the mesh.
    :return: The approximate diameter of the mesh surface.
    """
    vertices = np.asarray(mesh.vertices)
    if sample_size < len(vertices):
        sampled_vertices = vertices[random.sample(range(len(vertices)), sample_size)]
    else:
        sampled_vertices = vertices

    pairwise_distances = np.linalg.norm(sampled_vertices[:, np.newaxis] - sampled_vertices, axis=2)
    diameter = np.max(pairwise_distances)
    diameter = diameter * 100  # compensation for indoor/outdoor scaling
    print(f"Approximate Surface Diameter (Sampled): {diameter:.4f} cm")
    return diameter

def scale_point_cloud(mesh, scale_factor):
    mesh.scale(scale_factor, center=mesh.get_center())
    print(f"Scaled the point cloud by a factor of {scale_factor}.")
    return mesh

def compute_error_statistics(translation_errors, rotation_errors):
    mean_translation_error = np.mean(translation_errors)
    mean_rotation_error = np.mean(rotation_errors)

    below_mean_translation = np.sum(np.array(translation_errors) < mean_translation_error) / len(translation_errors) * 100
    above_mean_translation = np.sum(np.array(translation_errors) >= mean_translation_error) / len(translation_errors) * 100

    below_mean_rotation = np.sum(np.array(rotation_errors) < mean_rotation_error) / len(rotation_errors) * 100
    above_mean_rotation = np.sum(np.array(rotation_errors) >= mean_rotation_error) / len(rotation_errors) * 100

    print(f"Percentage of frames below mean translation error: {below_mean_translation:.2f}%")
    print(f"Percentage of frames above or equal to mean translation error: {above_mean_translation:.2f}%")
    print(f"Percentage of frames below mean rotation error: {below_mean_rotation:.2f}%")
    print(f"Percentage of frames above or equal to mean rotation error: {above_mean_rotation:.2f}%")

def compute_ema(values, alpha=0.5, beta=0.35, gamma=0.15):
    ema_values = [values[0], values[1]]
    for i in range(2, len(values)):
        ema_value = alpha * values[i] + beta * ema_values[-1] + gamma * ema_values[-2]
        ema_values.append(ema_value)
    return ema_values

def compute_consecutive_translation_error_differences(translation_errors, alpha=0.5, beta=0.35, gamma=0.15):
    diff_translation_errors = np.diff(translation_errors)
    ema_translation_errors = compute_ema(diff_translation_errors, alpha=alpha, beta=beta, gamma=gamma)
    smoothed_translation_errors = gaussian_filter1d(ema_translation_errors, sigma=9)
    return ema_translation_errors

def compute_consecutive_rotation_error_differences(rotation_errors, alpha=0.5, beta=0.35, gamma=0.15):
    diff_rotation_errors = np.diff(rotation_errors)
    ema_rotation_errors = compute_ema(diff_rotation_errors, alpha=alpha, beta=beta, gamma=gamma)
    smoothed_rotation_errors = gaussian_filter1d(ema_rotation_errors, sigma=9)
    return ema_rotation_errors

def plot_error_differences(errors, title, ylabel):
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    variance_error = np.var(errors)
    
    plt.figure(figsize=(10, 5))
    plt.plot(range(2, len(errors)), errors[2:], color='#1f9655', linestyle='-', alpha=0.5)
    plt.title(title, fontsize=40, fontweight='bold', color='brown')
    plt.xlabel('Pose index', fontsize=32.5, fontweight='bold', color='brown')
    plt.ylabel(ylabel, fontsize=32.5, fontweight='bold', color='brown')
    
    plt.axhline(mean_error, color='#eb0202', linestyle='--', linewidth=5, label=f'Mean: {mean_error:.4f}')
    plt.axhline(median_error, color='#0873b0', linestyle='-.', linewidth=5, label=f'Median: {median_error:.4f}')
    plt.axhline(mean_error + np.sqrt(variance_error), color='#b200b5', linestyle=':', linewidth=7.5, 
                label=f'+ SD: {(mean_error + np.sqrt(variance_error)):.4f}')
    plt.axhline(mean_error - np.sqrt(variance_error), color='#848616', linestyle=':', linewidth=7.5, 
                label=f'- SD: {(mean_error - np.sqrt(variance_error)):.4f}')
    
    ax = plt.gca()
    ax.tick_params(axis='both', labelsize=20, width=1.5)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(6))
    min_error = min(errors)
    max_error = max(errors)
    ax.set_ylim(min_error, max_error * 1.1)
    
    for spine in ax.spines.values():
        spine.set_linewidth(5)
    
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.00), fontsize=14, ncol=4,
              frameon=True, edgecolor="black", framealpha=1)
    plt.show()

def compute_translation_errors_per_pose(estimated_poses, ground_truth_poses):
    trans_errors = []
    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        trans_errors.append(trans_error)
    return trans_errors

def compute_rotation_errors_per_pose(estimated_poses, ground_truth_poses):
    rot_errors = []
    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        est_rot = R.from_matrix(est_pose[:3, :3])
        gt_rot = R.from_matrix(gt_pose[:3, :3])
        relative_rot = est_rot.inv() * gt_rot
        rot_errors.append(relative_rot.magnitude())
    return rot_errors

def plot_errors(errors, title, ylabel):
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    std_dev_error = np.std(errors)
    
    plt.rcParams.update({
        'font.weight': 'bold',
        'font.size': 14
    })

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(errors)), errors, color='#1f9655', alpha=0.5)
    ax.set_xlabel('Pose index', fontsize=32.5, fontweight='bold', color='brown')
    ax.set_ylabel(ylabel, fontsize=32.5, fontweight='bold', color='brown')
    
    max_error = max(errors)
    ax.set_ylim(0, max_error * 1.1)
    
    ax.axhline(mean_error, color='#eb0202', linestyle='--', linewidth=5, label=f'Mean: {mean_error:.4f}')
    ax.axhline(median_error, color='#0873b0', linestyle='-.', linewidth=5, label=f'Median: {median_error:.4f}')
    ax.axhline(mean_error + std_dev_error, color='#b200b5', linestyle=':', linewidth=7.5, 
               label=f'+ SD: {(mean_error + std_dev_error):.4f}')
    ax.axhline(mean_error - std_dev_error, color='#848616', linestyle=':', linewidth=7.5, 
               label=f'- SD: {(mean_error - std_dev_error):.4f}')
    
    ax.tick_params(axis='both', labelsize=20, width=1.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.00), fontsize=14, ncol=4,
              frameon=True, edgecolor="black", framealpha=1)
    for spine in ax.spines.values():
        spine.set_linewidth(5)
    plt.show()

def compute_error_distribution(errors, interval_length=0.01):
    max_error = max(errors)
    intervals = np.arange(0, max_error + interval_length, interval_length)
    frame_counts = np.histogram(errors, bins=intervals)[0]
    print(f"\nError Distribution (Interval Length = {interval_length}):")
    for i in range(len(intervals) - 1):
        lower_bound = intervals[i]
        upper_bound = intervals[i + 1]
        count = frame_counts[i]
        print(f"Interval [{lower_bound:.2f}, {upper_bound:.2f}): {count} frames")

def load_estimated_poses(file_path, count):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    poses = []
    i = 0
    k = 0
    while i < len(lines):
        if lines[i].strip().count(' ') == 2:
            i += 1
            pose = []
            for _ in range(4):
                pose.append([float(x) for x in lines[i].strip().split()])
                i += 1
            poses.append(np.array(pose))
            k += 1
            if k > count:
                break
        else:
            i += 1
    return poses

def load_ground_truth_poses(folder_path, count):
    poses = []
    i = 0
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith('.txt'):
            file_path = os.path.join(folder_path, filename)
            pose = np.loadtxt(file_path)
            poses.append(pose)
            i += 1
            if i > count:
                break
    return poses

def adjust_ground_truth_poses(gt_poses, scale_factor=1.0):
    first_pose_inv = np.linalg.inv(gt_poses[0])
    adjusted_poses = [first_pose_inv @ pose for pose in gt_poses]
    for pose in adjusted_poses:
        pose[:3, 3] /= scale_factor
        rotation_matrix = pose[:3, :3]
        rot = R.from_matrix(rotation_matrix)
        quat = rot.as_quat()
        quat /= np.linalg.norm(quat)
        pose[:3, :3] = R.from_quat(quat).as_matrix()
    return adjusted_poses

def adjust_poses(poses, scale_factor):
    for pose in poses:
        pose[:3, 3] /= scale_factor
    return poses

def draw_camera_trajectory(trajectory, color):
    # This function creates a thin LineSet (if needed)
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
        [np.sin(theta),  np.cos(theta), 0, 0],
        [0,             0,             1, 0],
        [0,             0,             0, 1]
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
    rmse = np.sqrt(np.mean(np.square(errors)))
    rmse_log = np.sqrt(np.mean(np.square(np.log1p(errors))))
    var_ATE = np.var(np.array(errors) ** 2)
    var_abs_rel = np.var(np.abs(errors))
    return ATE, abs_rel, rmse, rmse_log, var_ATE, var_abs_rel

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
            est_rel_pose = np.linalg.inv(est_pose_i) @ est_pose_j
            gt_rel_pose = np.linalg.inv(gt_pose_i) @ gt_pose_j
            trans_error = np.linalg.norm(est_rel_pose[:3, 3] - gt_rel_pose[:3, 3])
            trans_errors.append(trans_error)
        mean_trans_error = np.mean(trans_errors)
        total_errors.append(mean_trans_error)
    rpe = np.mean(total_errors)
    rpe_var = np.var(total_errors)
    return rpe, rpe_var

def compute_max_min_errors(estimated_poses, ground_truth_poses):
    trans_errors = []
    rot_errors = []
    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        trans_errors.append(trans_error)
        est_rot = R.from_matrix(est_pose[:3, :3])
        gt_rot = R.from_matrix(gt_pose[:3, :3])
        rot_error = est_rot.inv() * gt_rot
        rot_errors.append(rot_error.magnitude())
    max_trans_error = np.max(trans_errors)
    min_trans_error = np.min(trans_errors)
    max_rot_error = np.max(rot_errors)
    min_rot_error = np.min(rot_errors)
    return max_trans_error, min_trans_error, max_rot_error, min_rot_error

def compute_trajectory_length(poses):
    total_length = 0.0
    for i in range(1, len(poses)):
        previous_position = poses[i - 1][:3, 3]
        current_position = poses[i][:3, 3]
        distance = np.linalg.norm(current_position - previous_position)
        total_length += distance
    return total_length

# ===============================================================
# New: helper functions for thick trajectory display via tube meshes
# ===============================================================

def create_cylinder_between_points(p1, p2, radius, resolution=20):
    """
    Create a cylinder mesh between two 3D points. The default cylinder is aligned along the z-axis.
    This function rotates and translates the cylinder so that it spans from p1 to p2.
    """
    p1 = np.array(p1)
    p2 = np.array(p2)
    vec = p2 - p1
    height = np.linalg.norm(vec)
    if height < 1e-6:
        return None

    # Create cylinder (oriented along z-axis)
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height, resolution=resolution, split=4)
    cylinder.compute_vertex_normals()

    # Determine rotation that maps z-axis to the direction vector vec
    direction = vec / height
    z_axis = np.array([0, 0, 1])
    if np.allclose(direction, z_axis):
        R_mat = np.eye(3)
    elif np.allclose(direction, -z_axis):
        R_mat = R.from_euler('x', np.pi).as_matrix()
    else:
        axis = np.cross(z_axis, direction)
        axis_norm = np.linalg.norm(axis)
        if axis_norm > 1e-6:
            axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        R_mat = R.from_rotvec(axis * angle).as_matrix()

    cylinder.rotate(R_mat, center=np.array([0, 0, 0]))
    # Translate cylinder so that its center aligns with the midpoint of p1 and p2
    midpoint = (p1 + p2) / 2.0
    cylinder.translate(midpoint)
    return cylinder

class LineMesh:
    """
    Create a tube mesh along a set of 3D points by generating cylinder segments between consecutive points.
    This class mimics the trajectory display approach in your other script.
    """
    def __init__(self, points, radius=0.001, resolution=20, color=[0,1,0]):
        self.points = points
        self.radius = radius
        self.resolution = resolution
        self.color = color
        self.cylinder_segments = self.create_segments()

    def create_segments(self):
        segments = []
        for i in range(len(self.points) - 1):
            p1 = np.array(self.points[i])
            p2 = np.array(self.points[i+1])
            cyl = create_cylinder_between_points(p1, p2, self.radius, self.resolution)
            if cyl is not None:
                cyl.paint_uniform_color(self.color)
                segments.append(cyl)
        return segments

# ===============================================================
# Main function
# ===============================================================

def main(ply_file_path, estimated_poses_path, gt_poses_folder, theta):
    count = 10000
    sample_size = 1000

    # Load 3D surface as mesh and compute its diameter
    tissue_surface = o3d.io.read_triangle_mesh(ply_file_path)
    tissue_surface.compute_vertex_normals()
    diameter = compute_approximate_surface_diameter(tissue_surface, sample_size)

    # Load estimated poses
    estimated_poses = load_estimated_poses(estimated_poses_path, count)

    # Check if ground truth poses are available by looking for any .txt file in the folder
    gt_files = [f for f in os.listdir(gt_poses_folder) if f.endswith('.txt')] if os.path.isdir(gt_poses_folder) else []
    gt_available = len(gt_files) > 0

    if gt_available:
        # Load ground truth poses and perform error/pose adjustments
        ground_truth_poses = load_ground_truth_poses(gt_poses_folder, count)
        print("Ground truth poses available. Proceeding with full computations.")
        
        estimated_poses_er = estimated_poses.copy()
        ground_truth_poses_er = ground_truth_poses.copy()

        gt_trajectory_length = compute_trajectory_length(ground_truth_poses)
        estimated_trajectory_length = compute_trajectory_length(estimated_poses)
        
        scale_factor_est_er = estimated_trajectory_length / gt_trajectory_length
        estimated_poses_er = adjust_ground_truth_poses(estimated_poses_er, scale_factor_est_er)
        estimated_poses_er = [np.linalg.inv(pose) for pose in estimated_poses_er]
        ground_truth_poses_er = [np.linalg.inv(pose) for pose in ground_truth_poses_er]

        print(f"Ground Truth Trajectory Length: {gt_trajectory_length}")

        scale_factor_gt = gt_trajectory_length / estimated_trajectory_length
        ground_truth_poses = adjust_ground_truth_poses(ground_truth_poses, scale_factor_gt)
        gtScaled_trajectory_length = compute_trajectory_length(ground_truth_poses)
        ground_truth_poses = rotate_ground_truth_poses(ground_truth_poses, theta)

        scale_factor_est = 1.0
        estimated_poses = adjust_poses(estimated_poses, scale_factor_est)
        estimated_poses = [np.linalg.inv(pose) for pose in estimated_poses]
        ground_truth_poses = [np.linalg.inv(pose) for pose in ground_truth_poses]

        translation_scale_factor = 1.0
        for pose in estimated_poses:
            pose[:3, 3] /= translation_scale_factor
        for pose in ground_truth_poses:
            pose[:3, 3] /= translation_scale_factor

        tissue_surface.transform(np.eye(4))

        avg_rot_error, avg_trans_error, avg_total_error, var_rot_error, var_trans_error, var_total_error = compute_errors(estimated_poses_er, ground_truth_poses_er)
        print(f"Average Rotation Error: {avg_rot_error}, SD: {np.sqrt(var_rot_error)}")
        print(f"Average Translation Error: {avg_trans_error}, SD: {np.sqrt(var_trans_error)}")
        print(f"Average Total Error: {avg_total_error}, SD: {np.sqrt(var_total_error)}")

        ATE, abs_rel, rmse, rmse_log, var_ATE, var_abs_rel = compute_additional_metrics(estimated_poses_er, ground_truth_poses_er)
        print(f"Absolute Trajectory Error (ATE): {ATE}, SD: {np.sqrt(var_ATE)}")
        print(f"Absolute Relative Error (Abs Rel): {abs_rel}, SD: {np.sqrt(var_abs_rel)}")
        print(f"Root Mean Squared Error (RMSE): {rmse}")
        print(f"RMSE (log): {rmse_log}")

        final_trans_error, final_rot_error, final_total_error = compute_final_pose_distance(estimated_poses_er[-1], ground_truth_poses_er[-1])
        print(f"Final Pose Translation Error: {final_trans_error}")
        print(f"Final Pose Rotation Error: {final_rot_error}")
        print(f"Final Pose Total Error: {final_total_error}")

        rpe, rpe_var = compute_relative_pose_error(estimated_poses_er, ground_truth_poses_er)
        print(f"Relative Pose Error (RPE): {rpe}")
        print(f"Relative Pose Error SD (RPE_Var): {np.sqrt(rpe_var)}")
        
        max_trans_error, min_trans_error, max_rot_error, min_rot_error = compute_max_min_errors(estimated_poses_er, ground_truth_poses_er)
        print(f"Maximum Translation Error: {max_trans_error}")
        print(f"Minimum Translation Error: {min_trans_error}")
        print(f"Maximum Rotation Error: {max_rot_error}")
        print(f"Minimum Rotation Error: {min_rot_error}")

        print(f"Ground Truth Trajectory Length: {gtScaled_trajectory_length}")
        print(f"Estimated Trajectory Length: {estimated_trajectory_length}")
        print(f"GT scale factor: {scale_factor_gt/(1000*1.0589)}")
        
        translation_errors = compute_translation_errors_per_pose(estimated_poses_er, ground_truth_poses_er)
        rotation_errors = compute_rotation_errors_per_pose(estimated_poses_er, ground_truth_poses_er)
        compute_error_statistics(translation_errors, rotation_errors)
        
        alpha = 0.4
        beta  = 0.35
        gamma = 0.25
        diff_translation_errors = compute_consecutive_translation_error_differences(translation_errors, alpha, beta, gamma)
        diff_rotation_errors = compute_consecutive_rotation_error_differences(rotation_errors, alpha, beta, gamma)
        
        plot_errors(translation_errors, 'Translation errors per Pose', 'Translation error')
        plot_error_differences(diff_translation_errors, 'Translations', 'Error difference')
        plot_errors(rotation_errors, 'Rotation errors', 'Rotation error')
        plot_error_differences(diff_rotation_errors, 'Rotations', 'Error difference')

    else:
        print("No ground truth poses available. Displaying reconstructed surface with the estimated trajectory only.")
        # Skip GT-related computations and work only on estimated poses.
        scale_factor_est = 1.0
        estimated_poses = adjust_poses(estimated_poses, scale_factor_est)
        estimated_poses = [np.linalg.inv(pose) for pose in estimated_poses]

    # ===============================================================
    # Visualization using thick trajectory display via LineMesh (tube meshes)
    # ===============================================================
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(tissue_surface)

    # Extract the translation points from each estimated pose.
    est_points = [pose[:3, 3] for pose in estimated_poses]
    # Create a LineMesh for the estimated trajectory with the desired thickness and color (green)
    line_mesh_est = LineMesh(est_points, radius=0.0005, resolution=20, color=[0, 1, 0])
    for cyl in line_mesh_est.cylinder_segments:
        vis.add_geometry(cyl)

    if gt_available:
        gt_points = [pose[:3, 3] for pose in ground_truth_poses]
        # Create a LineMesh for the ground truth trajectory (red)
        line_mesh_gt = LineMesh(gt_points, radius=0.005, resolution=20, color=[1, 0, 0])
        for cyl in line_mesh_gt.cylinder_segments:
            vis.add_geometry(cyl)

    vis.run()
    vis.destroy_window()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize estimated and (if available) ground truth camera poses over a 3D tissue surface.")
    parser.add_argument("--ply-file", type=str, required=True, help="Path to the .ply file representing the 3D tissue surface.")
    parser.add_argument("--estimated-poses", type=str, required=True, help="Path to the estimated camera poses file (trajectory.txt).")
    parser.add_argument("--gt-poses-folder", type=str, required=True, help="Folder containing the ground truth camera poses files.")
    parser.add_argument("--theta", type=float, required=True, help="Rotation angle in degrees for the ground truth poses.")

    args = parser.parse_args()
    main(args.ply_file, args.estimated_poses, args.gt_poses_folder, args.theta)
