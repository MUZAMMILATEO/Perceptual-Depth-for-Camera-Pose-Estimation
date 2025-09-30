def read_camera_trajectories(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    trajectories = {}
    idx = 0
    while idx < len(lines):
        frame_info = lines[idx].strip()
        frame_number = int(frame_info.split()[0])
        pose_matrix = []
        for i in range(1, 5):
            pose_matrix.append(lines[idx + i].strip().split())
        trajectories[frame_number] = pose_matrix
        idx += 5

    return trajectories

def write_reformatted_trajectories(trajectories, output_file):
    with open(output_file, 'w') as file:
        max_frame_number = max(trajectories.keys())
        for frame_number in range(max_frame_number + 1):
            if frame_number in trajectories:
                pose_matrix = trajectories[frame_number]
                pose_list = [pose_matrix[row][col] for col in range(4) for row in range(4)]
                pose_string = ','.join(pose_list)
                file.write(pose_string + '\n')
                

if __name__ == "__main__":
    input_file_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track18/map/VF/trajectory.txt'
    output_file_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track18/map/VF/pose.txt'
    
    trajectories = read_camera_trajectories(input_file_path)
    write_reformatted_trajectories(trajectories, output_file_path)
