import numpy as np
import xml.etree.ElementTree as ET
import argparse

def parse_log_file(log_file_path):
    poses = {}
    with open(log_file_path, 'r') as f:
        lines = f.readlines()
        for i in range(0, len(lines), 5):
            frame_id = int(lines[i].split()[0])
            matrix = np.array([[float(val) for val in lines[i+1].split()],
                               [float(val) for val in lines[i+2].split()],
                               [float(val) for val in lines[i+3].split()],
                               [float(val) for val in lines[i+4].split()]])
            poses[frame_id] = matrix
    return poses

def parse_xml_file(xml_file_path):
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
    poses = {}
    for frame in root.findall('Frame'):
        filename = int(frame.find('Port_4').get('filename'))
        x = float(frame.find('Port_4').get('x'))
        y = float(frame.find('Port_4').get('y'))
        z = float(frame.find('Port_4').get('z'))
        qw = float(frame.find('Port_4').get('qw'))
        qx = float(frame.find('Port_4').get('qx'))
        qy = float(frame.find('Port_4').get('qy'))
        qz = float(frame.find('Port_4').get('qz'))
        
        # Convert quaternion to rotation matrix
        rot_matrix = quaternion_to_rotation_matrix(qw, qx, qy, qz)
        
        # Construct the transformation matrix
        transformation_matrix = np.eye(4)
        transformation_matrix[:3, :3] = rot_matrix
        transformation_matrix[:3, 3] = [x, y, z]
        
        poses[filename] = transformation_matrix
    return poses

def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    q = np.array([qw, qx, qy, qz])
    n = np.dot(q, q)
    if n < np.finfo(q.dtype).eps:
        return np.eye(3)
    
    q *= np.sqrt(2.0 / n)
    q = np.outer(q, q)
    
    return np.array([
        [1.0 - q[2, 2] - q[3, 3], q[1, 2] - q[3, 0], q[1, 3] + q[2, 0]],
        [q[1, 2] + q[3, 0], 1.0 - q[1, 1] - q[3, 3], q[2, 3] - q[1, 0]],
        [q[1, 3] - q[2, 0], q[2, 3] + q[1, 0], 1.0 - q[1, 1] - q[2, 2]]
    ])

def align_poses(estimated_poses, ground_truth_poses):
    if not estimated_poses or not ground_truth_poses:
        return estimated_poses
    
    first_estimated_pose = estimated_poses[min(estimated_poses.keys())]
    first_ground_truth_pose = ground_truth_poses[min(ground_truth_poses.keys())]
    
    alignment_transform = np.linalg.inv(first_estimated_pose) @ first_ground_truth_pose
    
    aligned_poses = {}
    for frame_id, pose in estimated_poses.items():
        aligned_pose = alignment_transform @ pose
        aligned_poses[frame_id] = aligned_pose
    
    return aligned_poses

def calculate_pose_differences(estimated_poses, ground_truth_poses):
    differences = []
    for frame_id in estimated_poses:
        if frame_id in ground_truth_poses:
            estimated_pose = estimated_poses[frame_id]
            ground_truth_pose = ground_truth_poses[frame_id]
            difference = np.linalg.inv(ground_truth_pose) @ estimated_pose
            differences.append((frame_id, estimated_pose, ground_truth_pose, difference))
    return differences

def compute_rmse(pose_differences):
    translation_errors = []
    rotation_errors = []
    
    for frame_id, estimated_pose, ground_truth_pose, difference in pose_differences:
        translation_error = np.linalg.norm(difference[:3, 3])
        rotation_error = np.arccos((np.trace(difference[:3, :3]) - 1) / 2)
        
        translation_errors.append(translation_error)
        rotation_errors.append(rotation_error)
    
    rmse_translation = np.sqrt(np.mean(np.array(translation_errors) ** 2))
    rmse_rotation = np.sqrt(np.mean(np.array(rotation_errors) ** 2))
    
    avg_translation_error = np.mean(translation_errors)
    avg_rotation_error = np.mean(rotation_errors)
    
    return rmse_translation, rmse_rotation, avg_translation_error, avg_rotation_error, translation_errors, rotation_errors

def main(estimated_poses_path, ground_truth_poses_path):
    estimated_poses = parse_log_file(estimated_poses_path)
    ground_truth_poses = parse_xml_file(ground_truth_poses_path)
    
    aligned_estimated_poses = align_poses(estimated_poses, ground_truth_poses)
    
    pose_differences = calculate_pose_differences(aligned_estimated_poses, ground_truth_poses)
    rmse_translation, rmse_rotation, avg_translation_error, avg_rotation_error, translation_errors, rotation_errors = compute_rmse(pose_differences)
    
    print(f'RMSE Translation: {rmse_translation}')
    print(f'RMSE Rotation: {rmse_rotation}')
    print(f'Average Translation Error: {avg_translation_error}')
    print(f'Average Rotation Error: {avg_rotation_error}')
    
    # Print individual errors and corresponding frame pairs
    for i, (frame_id, estimated_pose, ground_truth_pose, difference) in enumerate(pose_differences):
        print(f'Frame {frame_id}:')
        print(f'  Translation Error: {translation_errors[i]}')
        print(f'  Rotation Error: {rotation_errors[i]}')
        print(f'  Estimated Pose:\n{estimated_pose}')
        print(f'  Ground Truth Pose:\n{ground_truth_pose}')
    
    return rmse_translation, rmse_rotation, avg_translation_error, avg_rotation_error

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Calculate RMSE for camera poses.')
    parser.add_argument('--estimated_poses_path', type=str, required=True, help='Path to the estimated poses .log file')
    parser.add_argument('--ground_truth_poses_path', type=str, required=True, help='Path to the ground truth poses .xml file')
    parser.add_argument('--num_runs', type=int, default=1, help='Number of runs to average the RMSE')
    args = parser.parse_args()
    
    total_rmse_translation = 0
    total_rmse_rotation = 0
    total_avg_translation_error = 0
    total_avg_rotation_error = 0
    
    for _ in range(args.num_runs):
        rmse_translation, rmse_rotation, avg_translation_error, avg_rotation_error = main(args.estimated_poses_path, args.ground_truth_poses_path)
        total_rmse_translation += rmse_translation
        total_rmse_rotation += rmse_rotation
        total_avg_translation_error += avg_translation_error
        total_avg_rotation_error += avg_rotation_error
    
    avg_rmse_translation = total_rmse_translation / args.num_runs
    avg_rmse_rotation = total_rmse_rotation / args.num_runs
    avg_translation_error = total_avg_translation_error / args.num_runs
    avg_rotation_error = total_avg_rotation_error / args.num_runs
    
    print(f'Average RMSE Translation over {args.num_runs} runs: {avg_rmse_translation}')
    print(f'Average RMSE Rotation over {args.num_runs} runs: {avg_rmse_rotation}')
    print(f'Overall Average Translation Error over {args.num_runs} runs: {avg_translation_error}')
    print(f'Overall Average Rotation Error over {args.num_runs} runs: {avg_rotation_error}')
