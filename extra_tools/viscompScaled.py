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

def draw_camera_trajectory_tube(trajectory, color=[0,1,0], radius=0.005, sphere_radius=0.008, resolution=12):
    """Return a TriangleMesh representing a thick 'tube' trajectory."""
    meshes = []
    color = np.asarray(color, dtype=float)

    def cylinder_between(p0, p1, r, res):
        p0, p1 = np.asarray(p0), np.asarray(p1)
        v = p1 - p0
        L = np.linalg.norm(v)
        if L < 1e-9:
            return None
        v = v / L
        # Find orthonormal basis (v as z-axis)
        up = np.array([0, 0, 1.0])
        if abs(np.dot(v, up)) > 0.999:
            up = np.array([0, 1.0, 0])
        x = np.cross(up, v); x /= np.linalg.norm(x)
        y = np.cross(v, x)

        # Build local-to-world transform
        T = np.eye(4)
        T[:3, 0] = x
        T[:3, 1] = y
        T[:3, 2] = v
        T[:3, 3] = p0

        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=r, height=L, resolution=res, split=1)
        cyl.compute_vertex_normals()
        cyl.paint_uniform_color(color)
        cyl.transform(T)
        # shift cylinder so it spans p0->p1 (open3d creates along +Z centered at origin)
        cyl.translate([0, 0, L/2.0], relative=True)
        return cyl

    pts = [pose[:3, 3] for pose in trajectory]
    for i in range(1, len(pts)):
        seg = cylinder_between(pts[i-1], pts[i], radius, resolution)
        if seg is not None:
            meshes.append(seg)

    # Optional small spheres at poses (comment out if not needed)
    for p in pts:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius, resolution=resolution)
        s.compute_vertex_normals()
        s.paint_uniform_color(color)
        s.translate(p)
        meshes.append(s)

    if not meshes:
        return None
    tube = meshes[0]
    for m in meshes[1:]:
        tube += m
    return tube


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

    # Compute pairwise distances within the sampled vertices
    pairwise_distances = np.linalg.norm(sampled_vertices[:, np.newaxis] - sampled_vertices, axis=2)
    
    # Find the maximum distance
    diameter = np.max(pairwise_distances)
    diameter = diameter*100                                            # multiply by 100 to compensate for the indoor/outdoor to laparoscopy scaling
    
    print(f"Approximate Surface Diameter (Sampled): {diameter:.4f} cm")
    return diameter
    
def scale_point_cloud(mesh, scale_factor):
    """
    Scale the vertices of a 3D surface mesh uniformly by a given scale factor.
    :param mesh: The input 3D surface mesh (open3d.geometry.TriangleMesh).
    :param scale_factor: The factor by which to scale the mesh.
    :return: Scaled mesh.
    """
    # Scale the mesh in place
    mesh.scale(scale_factor, center=mesh.get_center())
    print(f"Scaled the point cloud by a factor of {scale_factor}.")
    return mesh

def compute_error_statistics(translation_errors, rotation_errors):
    # Compute the mean of translation and rotation errors
    mean_translation_error = np.mean(translation_errors)
    mean_rotation_error = np.mean(rotation_errors)

    # Calculate the percentage of frames below and above the mean translation error
    below_mean_translation = np.sum(np.array(translation_errors) < mean_translation_error) / len(translation_errors) * 100
    above_mean_translation = np.sum(np.array(translation_errors) >= mean_translation_error) / len(translation_errors) * 100

    # Calculate the percentage of frames below and above the mean rotation error
    below_mean_rotation = np.sum(np.array(rotation_errors) < mean_rotation_error) / len(rotation_errors) * 100
    above_mean_rotation = np.sum(np.array(rotation_errors) >= mean_rotation_error) / len(rotation_errors) * 100

    # Display the results
    print(f"Percentage of frames below mean translation error: {below_mean_translation:.2f}%")
    print(f"Percentage of frames above or equal to mean translation error: {above_mean_translation:.2f}%")

    print(f"Percentage of frames below mean rotation error: {below_mean_rotation:.2f}%")
    print(f"Percentage of frames above or equal to mean rotation error: {above_mean_rotation:.2f}%")

def compute_ema(values, alpha=0.5, beta=0.35, gamma=0.15):
    """
    Compute the Exponential Moving Average (EMA) of a sequence of values.
    :param values: List or array of values to smooth.
    :param alpha: Smoothing factor, between 0 and 1. The higher the alpha, the more weight is given to recent values.
    :return: Smoothed values as a list.
    """
    ema_values = [values[0], values[1]]  # Initialize with the first value
    for i in range(2, len(values)):
        ema_value = alpha * values[i] + beta * ema_values[-1] + gamma * ema_values[-2]
        ema_values.append(ema_value)
    return ema_values

def compute_consecutive_translation_error_differences(translation_errors, alpha=0.5, beta=0.35, gamma=0.15):
    # Compute the difference between consecutive translation errors
    diff_translation_errors = np.diff(translation_errors)
    # Apply Exponential Moving Average to smooth the differences
    ema_translation_errors = compute_ema(diff_translation_errors, alpha=alpha, beta=beta, gamma=gamma)
    # Apply Gaussian filter with a sigma value for additional smoothing
    smoothed_translation_errors = gaussian_filter1d(ema_translation_errors, sigma=9)
    return ema_translation_errors

def compute_consecutive_rotation_error_differences(rotation_errors, alpha=0.5, beta=0.35, gamma=0.15):
    # Compute the difference between consecutive rotation errors
    diff_rotation_errors = np.diff(rotation_errors)
    # Apply Exponential Moving Average to smooth the differences
    ema_rotation_errors = compute_ema(diff_rotation_errors, alpha=alpha, beta=beta, gamma=gamma)
    # Apply Gaussian filter with a sigma value for additional smoothing
    smoothed_rotation_errors = gaussian_filter1d(ema_rotation_errors, sigma=9)
    return ema_rotation_errors

def plot_error_differences(errors, title, ylabel):
    # Calculate mean, median, and variance
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    variance_error = np.var(errors)
    
    # Plot the smoothed error differences
    plt.figure(figsize=(10, 5))
    plt.plot(range(2, len(errors)), errors[2:], color='#1f9655', linestyle='-', alpha=0.5)  # Start from the second frame
    plt.title(title, fontsize=40, fontweight='bold', color='brown')
    plt.xlabel('Pose index', fontsize=32.5, fontweight='bold', color='brown')
    plt.ylabel(ylabel, fontsize=32.5, fontweight='bold', color='brown')
    
    plt.axhline(mean_error, color='#eb0202', linestyle='--', linewidth=5, label=f'Mean: {mean_error:.4f}')
    plt.axhline(median_error, color='#0873b0', linestyle='-.', linewidth=5, label=f'Median: {median_error:.4f}')
    plt.axhline(mean_error + np.sqrt(variance_error), color='#b200b5', linestyle=':', linewidth=7.5, label=f'+ SD: {(mean_error + np.sqrt(variance_error)):.4f}')
    plt.axhline(mean_error - np.sqrt(variance_error), color='#848616', linestyle=':', linewidth=7.5, label=f'- SD: {(mean_error - np.sqrt(variance_error)):.4f}')
    
    # Limit the number of ticks on the y-axis to a maximum of 6
    ax = plt.gca()  # Get current axis
    
    # Customize ticks with larger, bold font
    ax.tick_params(axis='both', labelsize=20, width=1.5)  # Increase tick width
    
    ax.yaxis.set_major_locator(ticker.MaxNLocator(6))  # Limit to 6 ticks on y-axis
    
    # Extend y-axis limit by 10% beyond the maximum value
    min_error = min(errors)
    max_error = max(errors)
    ax.set_ylim(min_error, max_error * 1.1)
    
    # Increase the thickness of the axis spines
    for spine in ax.spines.values():
        spine.set_linewidth(5)
    
    # Position the legend just above the plot data, centered
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.00), fontsize=14, ncol=4, frameon=True, edgecolor="black", framealpha=1)
    
    plt.show()



def compute_translation_errors_per_pose(estimated_poses, ground_truth_poses):
    trans_errors = []
    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        # Compute the translational error (Euclidean distance between translations)
        trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        trans_errors.append(trans_error)
    return trans_errors

def compute_rotation_errors_per_pose(estimated_poses, ground_truth_poses):
    rot_errors = []
    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        est_rot = R.from_matrix(est_pose[:3, :3])  # Estimated rotation matrix
        gt_rot = R.from_matrix(gt_pose[:3, :3])    # Ground truth rotation matrix
        
        # Relative rotation between estimated and ground truth
        relative_rot = est_rot.inv() * gt_rot
        
        # Rotation error as angle in radians
        rot_errors.append(relative_rot.magnitude())
    return rot_errors

def plot_errors(errors, title, ylabel):
    # Calculate mean, median, and standard deviation
    mean_error = np.mean(errors)
    median_error = np.median(errors)
    std_dev_error = np.std(errors)
    
    # Set font properties for Times New Roman, bold, and larger text size
    plt.rcParams.update({
        # 'font.family': 'serif',         # Use serif font family
        # 'font.serif': 'DejaVu Serif',   # Substitute with DejaVu Serif if Times New Roman is unavailable
        'font.weight': 'bold',          # Bold text
        'font.size': 14                 # Larger text size for all text
    })

    # Plot the errors as bars
    fig, ax = plt.subplots(figsize=(10, 5))
    # x = range(len(errors))
    # ax.plot(x, errors, color='b', alpha=0.7)
    # ax.fill_between(x, errors, color='b', alpha=0.3)
    
    ax.bar(range(len(errors)), errors, color='#1f9655', alpha=0.5)                #1f9655
    
    # Set titles and labels with bold style and larger size
    # ax.set_title(title, fontsize=40, fontweight='bold', color='brown')
    ax.set_xlabel('Pose index', fontsize=32.5, fontweight='bold', color='brown')
    ax.set_ylabel(ylabel, fontsize=32.5, fontweight='bold', color='brown')
    
    # Extend y-axis limit by 10% beyond the maximum value
    max_error = max(errors)
    ax.set_ylim(0, max_error * 1.1)
    
    ax.axhline(mean_error, color='#eb0202', linestyle='--', linewidth=5, label=f'Mean: {mean_error:.4f}')
    ax.axhline(median_error, color='#0873b0', linestyle='-.', linewidth=5, label=f'Median: {median_error:.4f}')
    ax.axhline(mean_error + std_dev_error, color='#b200b5', linestyle=':', linewidth=7.5, label=f'+ SD: {(mean_error + std_dev_error):.4f}')
    ax.axhline(mean_error - std_dev_error, color='#848616', linestyle=':', linewidth=7.5, label=f'- SD: {(mean_error - std_dev_error):.4f}')
    
    # Customize ticks with larger, bold font
    ax.tick_params(axis='both', labelsize=20, width=1.5)  # Increase tick width
    # Position the legend just above the plot data, centered
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.00), fontsize=14, ncol=4, frameon=True, edgecolor="black", framealpha=1)
    
    # Increase the thickness of the axis spines
    for spine in ax.spines.values():
        spine.set_linewidth(5)
    
    # Use tight layout to ensure everything fits within the figure
    # plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to keep legend inside the figure
    
    plt.show()

    
def compute_error_distribution(errors, interval_length=0.01):
    max_error = max(errors)
    intervals = np.arange(0, max_error + interval_length, interval_length)
    
    # Count frames in each subinterval
    frame_counts = np.histogram(errors, bins=intervals)[0]
    
    # Print the results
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
            k = k+1
            if k>count:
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
            i = i + 1
            if i>count:
                break
    return poses

def adjust_ground_truth_poses(gt_poses, scale_factor=1.0):
    # Inverse of the first pose to adjust all poses relative to the first one
    first_pose_inv = np.linalg.inv(gt_poses[0])
    adjusted_poses = [first_pose_inv @ pose for pose in gt_poses]
    
    for pose in adjusted_poses:
        # Scale the translation (3x1 vector in pose[:3, 3])
        pose[:3, 3] /= scale_factor
        
        # To scale the rotation, extract it as a rotation matrix
        rotation_matrix = pose[:3, :3]
        
        # Convert the rotation matrix to a quaternion for safe scaling
        rot = R.from_matrix(rotation_matrix)
        quat = rot.as_quat()  # Get the quaternion representation
        
        # Normalize the quaternion to avoid scaling rotation, ensuring unit length
        quat /= np.linalg.norm(quat)
        
        # Re-convert the normalized quaternion to a rotation matrix
        pose[:3, :3] = R.from_quat(quat).as_matrix()
    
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
    
def compute_max_min_errors(estimated_poses, ground_truth_poses):
    trans_errors = []
    rot_errors = []

    for est_pose, gt_pose in zip(estimated_poses, ground_truth_poses):
        # Compute translational error (Euclidean distance between translations)
        trans_error = np.linalg.norm(est_pose[:3, 3] - gt_pose[:3, 3])
        trans_errors.append(trans_error)

        # Compute rotational error (angle between rotation matrices)
        est_rot = R.from_matrix(est_pose[:3, :3])
        gt_rot = R.from_matrix(gt_pose[:3, :3])
        rot_error = est_rot.inv() * gt_rot
        rot_errors.append(rot_error.magnitude())

    # Calculate max and min translation and rotation errors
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



def main(ply_file_path, estimated_poses_path, gt_poses_folder, theta):

    count = 10000
    sample_size = 1000
    
    # Load 3D surface as mesh
    tissue_surface = o3d.io.read_triangle_mesh(ply_file_path)
    tissue_surface.compute_vertex_normals()
    
    # Compute and display the surface diameter
    diameter = compute_approximate_surface_diameter(tissue_surface, sample_size)

    # Load estimated poses
    estimated_poses = load_estimated_poses(estimated_poses_path, count)
    
    # ----------------
    # Collect exactly those frame-IDs we estimated
    frame_ids = []
    with open(estimated_poses_path, 'r') as traj_f:
        for line in traj_f:
            parts = line.strip().split()
            # header lines have exactly 3 entries: "counter counter frame_id"
            if len(parts) == 3:
                frame_ids.append(int(parts[0]))
    # ----------------

    
    estimated_poses_er = estimated_poses                               # use estimated_poses_er for error estimation at original scale    

    # Load ground truth poses
    ground_truth_poses = load_ground_truth_poses(gt_poses_folder, count)

    ground_truth_poses = []
    for fid in frame_ids:
        # assume GT filenames are zero-padded to 6 digits, e.g. "000004.txt"
        fname = f"{fid:06d}.txt"
        path = os.path.join(gt_poses_folder, fname)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing GT pose file: {path}")
        ground_truth_poses.append(np.loadtxt(path))
        
    ground_truth_poses_er = ground_truth_poses                         # use ground_truth_poses_er for error estimation at original scale
    
    #####################################################################
    
    # Compute trajectory lengths
    gt_trajectory_length = compute_trajectory_length(ground_truth_poses)
    estimated_trajectory_length = compute_trajectory_length(estimated_poses)
    
    scale_factor_est_er = estimated_trajectory_length / gt_trajectory_length
    estimated_poses_er = adjust_ground_truth_poses(estimated_poses_er, scale_factor_est_er)
    
    # Apply inverse transform on each estimated pose
    estimated_poses_er = [np.linalg.inv(pose) for pose in estimated_poses_er]
    
    ground_truth_poses_er = [np.linalg.inv(pose) for pose in ground_truth_poses_er]                            # comment it for NKI GT poses
    
    
    ####################################################################

    # Adjust ground truth poses with scaling factor and shift to identity
    
    print(f"Ground Truth Trajectory Length: {gt_trajectory_length}")
    
    scale_factor_gt = gt_trajectory_length / estimated_trajectory_length
    ground_truth_poses = adjust_ground_truth_poses(ground_truth_poses, scale_factor_gt)
    
    gtScaled_trajectory_length = compute_trajectory_length(ground_truth_poses)

    # Rotate ground truth poses
    ground_truth_poses = rotate_ground_truth_poses(ground_truth_poses, theta)

    # Adjust estimated poses with scaling factor
    scale_factor_est = 1.0  # Adjust this factor as needed
    estimated_poses = adjust_poses(estimated_poses, scale_factor_est)

    # Apply inverse transform on each estimated pose
    estimated_poses = [np.linalg.inv(pose) for pose in estimated_poses]
    
    ground_truth_poses = [np.linalg.inv(pose) for pose in ground_truth_poses]                            # comment it for NKI GT poses

    # Adjust scale factor for translation to minimize gap
    translation_scale_factor = 1.0
    for pose in estimated_poses:
        pose[:3, 3] /= translation_scale_factor
    for pose in ground_truth_poses:
        pose[:3, 3] /= translation_scale_factor

    # Aligning coordinate systems by rotating the point cloud
    rotation_matrix = np.eye(4)
    # rotation_matrix[1, 1] = -1
    # rotation_matrix[2, 2] = -1
    tissue_surface.transform(rotation_matrix)

    # Compute and print average errors and their variances
    avg_rot_error, avg_trans_error, avg_total_error, var_rot_error, var_trans_error, var_total_error = compute_errors(estimated_poses_er, ground_truth_poses_er)
    print(f"Average Rotation Error: {avg_rot_error}, SD: {np.sqrt(var_rot_error)}")
    print(f"Average Translation Error: {avg_trans_error}, SD: {np.sqrt(var_trans_error)}")
    print(f"Average Total Error: {avg_total_error}, SD: {np.sqrt(var_total_error)}")

    # Compute and print additional metrics and their variances
    ATE, abs_rel, rmse, rmse_log, var_ATE, var_abs_rel = compute_additional_metrics(estimated_poses_er, ground_truth_poses_er)
    print(f"Absolute Trajectory Error (ATE): {ATE}, SD: {np.sqrt(var_ATE)}")
    print(f"Absolute Relative Error (Abs Rel): {abs_rel}, SD: {np.sqrt(var_abs_rel)}")
    print(f"Root Mean Squared Error (RMSE): {rmse}")
    print(f"RMSE (log): {rmse_log}")

    # Compute and print the final pose distance
    final_trans_error, final_rot_error, final_total_error = compute_final_pose_distance(estimated_poses_er[-1], ground_truth_poses_er[-1])
    print(f"Final Pose Translation Error: {final_trans_error}")
    print(f"Final Pose Rotation Error: {final_rot_error}")
    print(f"Final Pose Total Error: {final_total_error}")

    # Compute and print relative pose error (RPE)
    rpe, rpe_var = compute_relative_pose_error(estimated_poses_er, ground_truth_poses_er)
    print(f"Relative Pose Error (RPE): {rpe}")
    print(f"Relative Pose Error SD (RPE_Var): {np.sqrt(rpe_var)}")
    
    # Compute max and min translation and rotation errors
    max_trans_error, min_trans_error, max_rot_error, min_rot_error = compute_max_min_errors(estimated_poses_er, ground_truth_poses_er)

    print(f"Maximum Translation Error: {max_trans_error}")
    print(f"Minimum Translation Error: {min_trans_error}")
    print(f"Maximum Rotation Error: {max_rot_error}")
    print(f"Minimum Rotation Error: {min_rot_error}")

    # Print trajectory lengths
    print(f"Ground Truth Trajectory Length: {gtScaled_trajectory_length}")
    print(f"Estimated Trajectory Length: {estimated_trajectory_length}")
    print(f"GT scale factor: {scale_factor_gt/1000}")
    
    # Compute per-pose translation and rotation errors
    translation_errors = compute_translation_errors_per_pose(estimated_poses_er, ground_truth_poses_er)
    rotation_errors = compute_rotation_errors_per_pose(estimated_poses_er, ground_truth_poses_er)
    
    # Compute and print error distribution for translation and rotation errors
    # compute_error_distribution(translation_errors, interval_length=0.001)
    # compute_error_distribution(rotation_errors, interval_length=0.01)
    
    # Call the new function to compute and display error statistics
    compute_error_statistics(translation_errors, rotation_errors)
    
    # Compute consecutive differences
    alpha = 0.4
    beta  = 0.35
    gamma = 0.25
    diff_translation_errors = compute_consecutive_translation_error_differences(translation_errors, alpha, beta, gamma)
    diff_rotation_errors = compute_consecutive_rotation_error_differences(rotation_errors, alpha, beta, gamma)
    
    # Plot translation errors
    plot_errors(translation_errors, 'Translation errors per Pose', 'Translation error')
    # Plot consecutive translation error differences
    plot_error_differences(diff_translation_errors, 'Translations', 'Error difference')
    
    # Plot rotation errors
    plot_errors(rotation_errors, 'Rotation errors', 'Rotation error')
    # Plot consecutive rotation error differences
    plot_error_differences(diff_rotation_errors, 'Rotations', 'Error difference')

    # Visualize
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(tissue_surface)

    # Draw trajectories
    # estimated_trajectory = draw_camera_trajectory(estimated_poses, [0, 1, 0])  # Red for estimated poses
    # ground_truth_trajectory = draw_camera_trajectory(ground_truth_poses, [1, 0, 0])  # Green for ground truth poses

    # vis.add_geometry(estimated_trajectory)
    # vis.add_geometry(ground_truth_trajectory)
    
    estimated_tube = draw_camera_trajectory_tube(estimated_poses, color=[0,1,0], radius=0.0005, sphere_radius=0.0005)
    ground_truth_tube = draw_camera_trajectory_tube(ground_truth_poses, color=[1,0,0], radius=0.0005, sphere_radius=0.0005)
    if estimated_tube is not None:
        vis.add_geometry(estimated_tube)
        vis.add_geometry(ground_truth_tube)
    
    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize estimated and ground truth camera poses over a 3D tissue surface.")
    parser.add_argument("--ply-file", type=str, required=True, help="Path to the .ply file representing the 3D tissue surface.")
    parser.add_argument("--estimated-poses", type=str, required=True, help="Path to the estimated camera poses file (trajectory.txt).")
    parser.add_argument("--gt-poses-folder", type=str, required=True, help="Folder containing the ground truth camera poses files.")
    parser.add_argument("--theta", type=float, required=True, help="Rotation angle in degrees for the ground truth poses.")

    args = parser.parse_args()

    main(args.ply_file, args.estimated_poses, args.gt_poses_folder, args.theta)
