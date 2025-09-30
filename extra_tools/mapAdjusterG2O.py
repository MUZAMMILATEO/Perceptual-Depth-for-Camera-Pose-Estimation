import faulthandler
faulthandler.enable()

import pickle
import g2o
import numpy as np

# Load the poses_register dictionary
inputPath = "/home/khanm/workfolder/Muzammil_SLAM/output/track2/volumetric_fusion/VF0.pkl"
with open(inputPath, "rb") as f:
    poses_register = pickle.load(f)

# Extract estimated poses
initial_poses = poses_register["estimated_pose"]
N = len(initial_poses)  # Total number of frames

# Generate revisiting pairs
revisiting_pairs = [(i, N - i - 1) for i in range(N // 2)]

# Initialize optimizer
optimizer = g2o.SparseOptimizer()

# Add nodes for all poses
for i, pose in enumerate(initial_poses):
    if pose.shape != (4, 4) or not np.allclose(pose[3, :], [0, 0, 0, 1]):
        print(f"Invalid pose at index {i}: \n{pose}")
        raise ValueError(f"Pose {i} is not a valid SE(3) matrix.")
    vertex = g2o.VertexSE3()
    vertex.set_id(i)
    vertex.set_estimate(g2o.Isometry3d(pose))
    if i == 0:  # Fix the first pose
        vertex.set_fixed(True)
    optimizer.add_vertex(vertex)

# Add edges for consecutive frames
for i in range(N - 1):
    try:
        relative_transform = np.linalg.inv(initial_poses[i]) @ initial_poses[i + 1]
    except np.linalg.LinAlgError:
        print(f"Pose at index {i} is not invertible!")
        raise
    edge = g2o.EdgeSE3()
    edge.set_vertex(0, optimizer.vertex(i))
    edge.set_vertex(1, optimizer.vertex(i + 1))
    edge.set_measurement(g2o.Isometry3d(relative_transform))
    edge.set_information(np.eye(6))  # Identity matrix as the information weight
    optimizer.add_edge(edge)

# Add revisiting constraints
for i, j in revisiting_pairs:
    edge = g2o.EdgeSE3()
    edge.set_vertex(0, optimizer.vertex(i))
    edge.set_vertex(1, optimizer.vertex(j))
    edge.set_measurement(g2o.Isometry3d(np.eye(4)))  # Identity transform
    edge.set_information(np.eye(6) * 10)  # Higher weight for revisiting constraint
    optimizer.add_edge(edge)

# Ensure the vertex IDs are unique and sequential  
print(f"Number of vertices: {len(optimizer.vertices())}")
print(f"Number of edges: {len(optimizer.edges())}")
    
# Optimize the graph
optimizer.initialize_optimization()
print("Optimizer initiated!")
optimizer.optimize(1)  # Number of iterations
print("Optimization finished!")

# Extract optimized poses
optimized_poses = []
for i in range(N):
    vertex = optimizer.vertex(i)
    optimized_poses.append(vertex.estimate().matrix())
    
# Update the poses_register dictionary
poses_register["optimized_pose"] = optimized_poses

# Save the updated dictionary
outputPath = "/home/khanm/workfolder/Muzammil_SLAM/output/track2/volumetric_fusion/VF.pkl"
with open(outputPath, "wb") as f:
    pickle.dump(poses_register, f)