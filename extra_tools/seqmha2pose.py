"""
Ground truth poses are stored in .mha files from 3D slicer datasets.
This script extracts the transformation matrices from the .mha file.

- Reading the file: The script reads the entire content of the file.
- Regular expression: The pattern Seq_Frame\d+_Sequence_1Transform\s*=\s*([-\d.\s]+) matches lines that contain transformation matrices.
- Parsing and reshaping: The matched transformation matrices are split into individual numbers, converted to floats, and reshaped into 4x4 matrices using numpy.
- Storing matrices: Each matrix is stored in a list for further use.

This script will print each transformation matrix for each frame in the file. Adjust the file_path variable to point to your actual file location.

Example command line to run this script:
# python ./extra_tools/seqmha2pose.py --file_path /path/to/your/file.mha --output /path/to/output/folder --calib /path/to/calibration/file.txt
"""

import re
import numpy as np
import argparse
import pickle


def extract_transformation_matrices(file_path, calib, fps=None, fps_limit=None):
    with open(file_path, 'r') as file:
        content = file.read()

    # Regular expression to match transformation matrices
    pattern = re.compile(r'Seq_Frame\d+.*Transform\s*=\s*([-\d.eE\s]+)')
    matches = pattern.findall(content)

    # Read calibration file
    cam2em = np.loadtxt(calib)

    # Limit the number of frames if fps and fps_limit are provided
    if fps is not None and fps_limit is not None:
        step = int(fps / fps_limit)
        matches = matches[::step]
        print(f"Reduced the number of frame poses from {fps} fps to {fps_limit} fps.")

    matrices = []
    for match in matches:
        # Split the matched string into individual numbers and convert to float
        numbers = list(map(float, match.split()))
        # Reshape the list of numbers into a 4x4 matrix
        matrix = np.array(numbers).reshape(4, 4)
        # Apply the calibration matrix
        matrix = np.dot(matrix, cam2em)
        matrices.append(matrix)
    return matrices


def adjust_ground_truth_poses(gt_poses, scale_factor=1.0):
    for pose in gt_poses:
        pose[:3, 3] /= scale_factor

    first_pose_inv = np.linalg.inv(gt_poses[0])
    adjusted_poses = [first_pose_inv @ pose for pose in gt_poses]

    # # Rotating the poses to match the tissue surface orientation
    # rotation_matrix = np.array([[1, 0, 0, 0],
    #                             [0, 1, 0, 0],
    #                             [0, 0, 1, 0],
    #                             [0, 0, 0, 1]])
    # adjusted_poses = [rotation_matrix @ pose for pose in adjusted_poses]

    return adjusted_poses


def main():
    # Create argument parser
    parser = argparse.ArgumentParser(description='Extract transformation matrices from .mha file.')
    parser.add_argument('--file_path', type=str, help='Path to the .mha file', required=True)
    parser.add_argument('--output', type=str, help='Path to the output folder', required=True)
    parser.add_argument('--calib', type=str, help='Path to cam2em calibration file', required=True)
    parser.add_argument("--scale_gt", type=float, default=1, required=False, help="Scale factor for ground truth poses.")
    parser.add_argument('--fps', type=int, default=None, help='Amout of frames per second in the video')
    parser.add_argument('--fps_limit', type=int, default=None, help='Amout to limit the frames per second to')
    args = parser.parse_args()

    # Extract transformation matrices
    matrices = extract_transformation_matrices(args.file_path, args.calib, fps=args.fps, fps_limit=args.fps_limit)
    adjusted_poses = adjust_ground_truth_poses(matrices, scale_factor=args.scale_gt)

    poses_register = dict()
    poses_register["frame_number"] = []
    poses_register["estimated_pose"] = []

    # Write matrices to output files
    for i, (matrix, adjusted_pose) in enumerate(zip(matrices, adjusted_poses)):
        # np.savetxt(args.output + r'\pose' + r'\{:06d}.txt'.format(i), matrix)
        np.savetxt(args.output + r'{:06d}.txt'.format(i), matrix)

        # Write matrices to pickle file for ground truth reconstruction
        poses_register["frame_number"].append(i)
        poses_register["estimated_pose"].append(adjusted_pose)

    with open(args.output + r'\volumetric_fusion' + r'\GT_poses.pkl', "wb") as a_file:
        pickle.dump(poses_register, a_file)


if __name__ == '__main__':
    main()
