import numpy as np

def parse_pose_string(pose_str):
    data = pose_str.split()
    # Extract numerical values from string and convert to float
    x, y, z = float(data[0].split('=')[1][1:-1]), float(data[1].split('=')[1][1:-1]), float(data[2].split('=')[1][1:-1])
    qw, qx, qy, qz = float(data[3].split('=')[1][1:-1]), float(data[4].split('=')[1][1:-1]), float(data[5].split('=')[1][1:-1]), float(data[6].split('=')[1][1:-2])
    return x, y, z, qw, qx, qy, qz


def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """
    Convert quaternion to rotation matrix.
    """
    rotation_matrix = np.array([
        [1 - 2 * (qy**2 + qz**2), 2 * (qx*qy - qz*qw), 2 * (qx*qz + qy*qw)],
        [2 * (qx*qy + qz*qw), 1 - 2 * (qx**2 + qz**2), 2 * (qy*qz - qx*qw)],
        [2 * (qx*qz - qy*qw), 2 * (qy*qz + qx*qw), 1 - 2 * (qx**2 + qy**2)]
    ])
    return rotation_matrix

def quaternion_conjugate(qw, qx, qy, qz):
    """
    Calculate the conjugate of a quaternion.
    """
    return qw, -qx, -qy, -qz

def quaternion_multiply(q1, q2):
    """
    Multiply two quaternions.
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
    return w, x, y, z

def calculate_relative_pose(reference_pose, pose):
    ref_x, ref_y, ref_z, ref_qw, ref_qx, ref_qy, ref_qz = reference_pose
    x, y, z, qw, qx, qy, qz = pose

    # Convert quaternion to rotation matrix for both poses
    ref_rotation_matrix = quaternion_to_rotation_matrix(ref_qw, ref_qx, ref_qy, ref_qz)
    rotation_matrix = quaternion_to_rotation_matrix(qw, qx, qy, qz)

    # Calculate relative translation
    relative_translation = np.dot(ref_rotation_matrix.T, np.array([[x - ref_x], [y - ref_y], [z - ref_z]]))

    # Calculate relative rotation
    relative_rotation = quaternion_multiply(quaternion_conjugate(ref_qw, ref_qx, ref_qy, ref_qz), (qw, qx, qy, qz))

    return relative_translation, relative_rotation

def main(input_file, output_file):
    with open(input_file, 'r') as f:
        lines = f.readlines()

    # Parse the reference pose
    reference_pose = parse_pose_string(lines[0])

    with open(output_file, 'w') as f:
        # Write reference pose as is
        f.write(lines[0])

        # Parse subsequent poses, calculate relative poses, and write to output file
        for line in lines[1:]:
            pose = parse_pose_string(line)
            relative_translation, relative_rotation = calculate_relative_pose(reference_pose, pose)
            # Write relative pose to output file
            f.write(f'x="{relative_translation[0][0]}" y="{relative_translation[1][0]}" z="{relative_translation[2][0]}" ' +
                    f'qw="{relative_rotation[0]}" qx="{relative_rotation[1]}" qy="{relative_rotation[2]}" qz="{relative_rotation[3]}"\n')

if __name__ == "__main__":
    main("/home/khanm/workfolder/Muzammil_SLAM/extra_tools/input.txt", "/home/khanm/workfolder/Muzammil_SLAM/extra_tools/output.txt")
