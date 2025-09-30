import pickle
import gtsam
from gtsam import Pose3, Rot3, Point3, BetweenFactorPose3
import numpy as np

# Load the poses_register dictionary
input_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track2/volumetric_fusion/VF0.pkl"
with open(input_path, "rb") as f:
    poses_register = pickle.load(f)

# Extract estimated poses
initial_poses = poses_register["estimated_pose"]
N = len(initial_poses)  # Total number of frames

# Generate revisiting pairs
revisiting_pairs = [(i, N - i - 1) for i in range(N // 2)]

# Initialize pose graph
graph = gtsam.NonlinearFactorGraph()
initial_estimates = gtsam.Values()

# Add nodes and consecutive frame constraints
for i, pose in enumerate(initial_poses):
    # Ensure pose is a valid SE(3) transformation matrix
    if pose.shape != (4, 4) or not np.allclose(pose[3, :], [0, 0, 0, 1]):
        print(f"Invalid pose at index {i}: \n{pose}")
        raise ValueError(f"Pose {i} is not a valid SE(3) matrix.")
    
    # Add the node
    rot = Rot3(pose[:3, :3])
    trans = Point3(pose[:3, 3])
    initial_estimates.insert(i, Pose3(rot, trans))
    
    # Add edge for consecutive frames
    if i > 0:
        relative_transform = np.linalg.inv(initial_poses[i - 1]) @ initial_poses[i]
        rel_rot = Rot3(relative_transform[:3, :3])
        rel_trans = Point3(relative_transform[:3, 3])
        noise_model = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6))
        graph.add(BetweenFactorPose3(i - 1, i, Pose3(rel_rot, rel_trans), noise_model))

# Add revisiting constraints
for i, j in revisiting_pairs:
    noise_model = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * 0.1)  # Lower noise for revisiting constraint
    graph.add(BetweenFactorPose3(i, j, Pose3(), noise_model))

# Optimize the graph
optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_estimates)
result = optimizer.optimize()

# Extract optimized poses
optimized_poses = []
for i in range(N):                                    # set range to N if you want to save all the repeated poses
    pose = result.atPose3(i)
    optimized_matrix = np.eye(4)
    optimized_matrix[:3, :3] = pose.rotation().matrix()
    optimized_matrix[:3, 3] = pose.translation()
    optimized_poses.append(optimized_matrix)

# Update the poses_register dictionary
poses_register["estimated_pose"] = optimized_poses

# Save the updated dictionary
output_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track2/volumetric_fusion/VF.pkl"
with open(output_path, "wb") as f:
    pickle.dump(poses_register, f)

print("Optimization complete. Optimized poses saved!")
