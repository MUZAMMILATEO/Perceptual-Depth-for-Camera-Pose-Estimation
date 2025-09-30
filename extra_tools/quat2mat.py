import numpy as np
from scipy.spatial.transform import Rotation as R
import argparse

def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    return R.from_quat([qx, qy, qz, qw]).as_matrix()

def generate_camera_pose_matrix(x, y, z, qw, qx, qy, qz):
    translation_vector = np.array([x, y, z])
    rotation_matrix = quaternion_to_rotation_matrix(qw, qx, qy, qz)
    # Create a homogeneous transformation matrix
    pose_matrix = np.eye(4)
    pose_matrix[:3, :3] = rotation_matrix
    pose_matrix[:3, 3] = translation_vector
    return pose_matrix

def main(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()

    i = True
    
    with open(output_file, 'w') as f:
        for line in lines:
            data = line.strip().split()
            x, y, z = float(data[0].split('=')[1][1:-1]), float(data[1].split('=')[1][1:-1]), float(data[2].split('=')[1][1:-1])
            
            if i:
                x0 = x
                y0 = y
                z0 = z
                i = False
            
            qw, qx, qy, qz = float(data[3].split('=')[1][1:-1]), float(data[4].split('=')[1][1:-1]), float(data[5].split('=')[1][1:-1]), float(data[6].split('=')[1][1:-2])
            camera_pose_matrix = generate_camera_pose_matrix(x - x0, y - y0, z - z0, qw, qx, qy, qz)
            f.write("Camera Pose Matrix:\n")
            np.savetxt(f, camera_pose_matrix, fmt='%.6f')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate camera pose matrices from positional data.')
    parser.add_argument('input_file', type=str, help='Input text file containing positional data')
    parser.add_argument('output_file', type=str, help='Output text file to write camera pose matrices')
    args = parser.parse_args()
    
    main(args.input_file, args.output_file)
