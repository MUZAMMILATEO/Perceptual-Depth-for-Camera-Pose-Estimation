import argparse
import numpy as np

def read_camera_poses(file_path):
    """
    Read camera poses from a text file.
    Each pose is represented as a 4x4 transformation matrix.
    """
    poses = []
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for i in range(0, len(lines), 5):
            pose_lines = lines[i+1:i+5]
            pose_matrix = np.loadtxt(pose_lines)
            poses.append(pose_matrix)
    return poses

def compute_pose_error(pose1, pose2):
    """
    Compute the pose error between two camera poses.
    Returns the rotation difference (in degrees) and translation difference (in meters).
    """
    # Extract rotation and translation components
    R1, t1 = pose1[:3, :3], pose1[:3, 3]
    R2, t2 = pose2[:3, :3], pose2[:3, 3]
    
    # Compute rotation difference using angle-axis representation
    angle = np.arccos((np.trace(np.dot(R1.T, R2)) - 1) / 2)
    rotation_difference = np.degrees(angle)
    
    # Compute translation difference
    translation_difference = np.linalg.norm(t2 - t1)
    
    return rotation_difference, translation_difference

def main():
    parser = argparse.ArgumentParser(description='Compute pose error between camera poses in two files')
    parser.add_argument('file1', help='Path to the first file containing camera poses')
    parser.add_argument('file2', help='Path to the second file containing camera poses')
    args = parser.parse_args()
    
    # Read camera poses from files
    file1_poses = read_camera_poses(args.file1)
    file2_poses = read_camera_poses(args.file2)
    
    # Compute pose error, rotation difference, and translation difference
    for i, (pose1, pose2) in enumerate(zip(file1_poses, file2_poses), start=1):
        rotation_difference, translation_difference = compute_pose_error(pose1, pose2)
        print(f"Pose {i}:")
        print("Rotation Difference:", rotation_difference, "degrees")
        print("Translation Difference:", translation_difference, "meters")
        print()

if __name__ == "__main__":
    main()
