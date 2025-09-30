import os
import cv2
import numpy as np
import gtsam
from gtsam import Pose3, Rot3, Point3
import argparse
from gtsam.utils import plot

def parse_estimated_poses(filename):
    """
    Parse the estimated poses from the text file.
    Args:
        filename: Path to the text file containing estimated poses.
    Returns:
        List of 4x4 numpy arrays representing the estimated poses.
    """
    poses = []
    with open(filename, 'r') as file:
        lines = file.readlines()
        for i in range(0, len(lines), 5):
            # Read the pose matrix
            pose = np.eye(4)
            pose[0, :] = list(map(float, lines[i + 1].strip().split()))
            pose[1, :] = list(map(float, lines[i + 2].strip().split()))
            pose[2, :] = list(map(float, lines[i + 3].strip().split()))
            pose[3, :] = list(map(float, lines[i + 4].strip().split()))
            poses.append(pose)
    return poses

def add_bundle_adjustment_factors(graph, initial_estimate, estimated_poses, images, depth_maps, K):
    """
    Add bundle adjustment factors to the graph.
    Args:
        graph: GTSAM factor graph.
        initial_estimate: GTSAM Values object with initial estimates.
        estimated_poses: List of estimated poses (4x4 numpy arrays).
        images: List of corresponding color images.
        depth_maps: List of corresponding depth maps.
        K: Intrinsic camera matrix.
    """
    # Feature detector
    orb = cv2.ORB_create()
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # Add points and observations
    for i, (pose, image, depth_map_path) in enumerate(zip(estimated_poses, images, depth_maps)):
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        kp, des = orb.detectAndCompute(img, None)

        # Load the depth map
        depth_map = np.load(depth_map_path)
        
        for j, kp_pt in enumerate(kp):
            u, v = kp_pt.pt
            u, v = int(u), int(v)
            
            if u < 0 or u >= depth_map.shape[1] or v < 0 or v >= depth_map.shape[0]:
                continue
            
            z = depth_map[v, u]

            if z <= 0:
                continue

            x = (u - K.fx()) * z / K.fx()
            y = (v - K.fy()) * z / K.fy()

            point = Point3(x, y, z)
            point_index = gtsam.symbol('p', i * len(kp) + j)

            if point_index not in initial_estimate.keys():
                initial_estimate.insert(point_index, point)

            noise = gtsam.noiseModel.Isotropic.Sigma(2, 1.0)
            graph.add(gtsam.GenericProjectionFactorCal3_S2(
                gtsam.Point2(u, v), noise, gtsam.symbol('x', i), point_index, K))

def create_pose_graph(estimated_poses, images, depth_maps, K, threshold=10, odom_weight=0.01, additional_constraint_distances=[10, 20, 30, 40, 50]):
    """
    Create a pose graph for optimization using estimated poses and loop closures.
    Args:
        estimated_poses: List of estimated poses (4x4 numpy arrays).
        images: List of corresponding color images.
        depth_maps: List of corresponding depth maps.
        K: Intrinsic camera matrix.
        threshold: ORB feature matching threshold to identify loop closures.
        odom_weight: Weight for the odometry constraints.
        additional_constraint_distances: List of distances between frames for additional constraints.
    Returns:
        Optimized poses as a list of 4x4 numpy arrays.
    """
    # Initialize the graph
    graph = gtsam.NonlinearFactorGraph()
    initial_estimate = gtsam.Values()

    num_frames = min(len(estimated_poses), len(images), len(depth_maps))

    # Add a prior on the first pose
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6]*6))
    for i in range(num_frames):
        pose = estimated_poses[i]
        t = pose[:3, 3]
        R = pose[:3, :3]
        p = Pose3(Rot3(R), Point3(t))
        initial_estimate.insert(gtsam.symbol('x', i), p)
        
        if i == 0:
            graph.add(gtsam.PriorFactorPose3(gtsam.symbol('x', i), p, prior_noise))

    # Add relative pose constraints with increased weight
    odom_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([odom_weight]*6))
    for i in range(1, num_frames):
        t_prev = estimated_poses[i-1][:3, 3]
        R_prev = estimated_poses[i-1][:3, :3]
        p1 = Pose3(Rot3(R_prev), Point3(t_prev))
        
        t_curr = estimated_poses[i][:3, 3]
        R_curr = estimated_poses[i][:3, :3]
        p2 = Pose3(Rot3(R_curr), Point3(t_curr))
        
        rel_pose = p1.between(p2)
        graph.add(gtsam.BetweenFactorPose3(gtsam.symbol('x', i-1), gtsam.symbol('x', i), rel_pose, odom_noise))

    # Add additional constraints between non-consecutive frames to create a denser pose graph
    for distance in additional_constraint_distances:
        for i in range(num_frames):
            if i + distance < num_frames:
                t_prev = estimated_poses[i][:3, 3]
                R_prev = estimated_poses[i][:3, :3]
                p1 = Pose3(Rot3(R_prev), Point3(t_prev))
                
                t_curr = estimated_poses[i + distance][:3, 3]
                R_curr = estimated_poses[i + distance][:3, :3]
                p2 = Pose3(Rot3(R_curr), Point3(t_curr))
                
                rel_pose = p1.between(p2)
                graph.add(gtsam.BetweenFactorPose3(gtsam.symbol('x', i), gtsam.symbol('x', i + distance), rel_pose, odom_noise))

    # Detect loop closures using ORB features (if any)
    orb = cv2.ORB_create()
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    for i in range(num_frames):
        img1 = cv2.imread(images[i], cv2.IMREAD_GRAYSCALE)
        kp1, des1 = orb.detectAndCompute(img1, None)
        for j in range(i + 1, num_frames):
            img2 = cv2.imread(images[j], cv2.IMREAD_GRAYSCALE)
            kp2, des2 = orb.detectAndCompute(img2, None)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            if len(matches) > threshold:
                t_prev = estimated_poses[i][:3, 3]
                R_prev = estimated_poses[i][:3, :3]
                p1 = Pose3(Rot3(R_prev), Point3(t_prev))
                
                t_curr = estimated_poses[j][:3, 3]
                R_curr = estimated_poses[j][:3, :3]
                p2 = Pose3(Rot3(R_curr), Point3(t_curr))
                
                rel_pose = p1.between(p2)
                graph.add(gtsam.BetweenFactorPose3(gtsam.symbol('x', i), gtsam.symbol('x', j), rel_pose, odom_noise))

    # Add bundle adjustment factors
    add_bundle_adjustment_factors(graph, initial_estimate, estimated_poses[:num_frames], images[:num_frames], depth_maps[:num_frames], K)

    # Optimize the graph
    params = gtsam.LevenbergMarquardtParams()
    params.setVerbosity("TERMINATION")
    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_estimate, params)
    result = optimizer.optimize()
    
    optimized_poses = []
    for i in range(num_frames):
        p = result.atPose3(gtsam.symbol('x', i))
        R = p.rotation().matrix()
        t = p.translation()
        optimized_pose = np.eye(4)
        optimized_pose[:3, :3] = R
        optimized_pose[:3, 3] = t
        optimized_poses.append(optimized_pose)

    return optimized_poses

def save_optimized_poses(optimized_poses, output_file):
    """
    Save the optimized poses to a text file.
    Args:
        optimized_poses: List of 4x4 numpy arrays representing the optimized poses.
        output_file: Path to the output text file.
    """
    with open(output_file, 'w') as file:
        for i, pose in enumerate(optimized_poses):
            file.write(f"{i} {i} {i+1}\n")
            for row in pose:
                file.write(" ".join(map(str, row)) + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pose Graph Optimization with Loop Closures')
    parser.add_argument('--input_file', type=str, required=True, help='Path to the input file containing estimated poses')
    parser.add_argument('--images_folder', type=str, required=True, help='Path to the folder containing corresponding color images')
    parser.add_argument('--depth_folder', type=str, required=True, help='Path to the folder containing corresponding depth maps')
    parser.add_argument('--output_file', type=str, required=True, help='Path to the output file to save optimized poses')
    parser.add_argument('--additional_constraint_distances', nargs='+', type=int, default=[10, 20, 30, 40, 50], help='Distances between frames for additional constraints')
    parser.add_argument('--odom_weight', type=float, default=0.01, help='Weight for odometry constraints')
    parser.add_argument('--fx', type=float, required=True, help='Focal length in x direction')
    parser.add_argument('--fy', type=float, required=True, help='Focal length in y direction')
    parser.add_argument('--cx', type=float, required=True, help='Principal point x coordinate')
    parser.add_argument('--cy', type=float, required=True, help='Principal point y coordinate')
    args = parser.parse_args()

    # Check if input file exists
    if not os.path.isfile(args.input_file):
        print(f"Input file {args.input_file}) does not exist.")
        exit(1)

    # Check if images folder exists
    if not os.path.isdir(args.images_folder):
        print(f"Images folder {args.images_folder} does not exist.")
        exit(1)

    # Check if depth folder exists
    if not os.path.isdir(args.depth_folder):
        print(f"Depth folder {args.depth_folder} does not exist.")
        exit(1)

    # Parse estimated poses from the input file
    estimated_poses = parse_estimated_poses(args.input_file)

    # Get list of image paths
    images = sorted([os.path.join(args.images_folder, img) for img in os.listdir(args.images_folder) if img.endswith(('.png', '.jpg', '.jpeg'))])

    # Get list of depth map paths
    depth_maps = sorted([os.path.join(args.depth_folder, img) for img in os.listdir(args.depth_folder) if img.endswith('.npy')])

    if len(estimated_poses) != len(images):
        print(f"The number of estimated poses ({len(estimated_poses)}) does not match the number of images ({len(images)}).")
        exit(1)

    if len(estimated_poses) != len(depth_maps):
        print(f"The number of estimated poses ({len(estimated_poses)}) does not match the number of depth maps ({len(depth_maps)}).")
        exit(1)

    # Intrinsic camera matrix
    K = gtsam.Cal3_S2(args.fx, args.fy, 0.0, args.cx, args.cy)

    # Create and optimize the pose graph with loop closures and bundle adjustment
    optimized_poses = create_pose_graph(estimated_poses, images, depth_maps, K, odom_weight=args.odom_weight, additional_constraint_distances=args.additional_constraint_distances)

    # Save the optimized poses to the output file
    save_optimized_poses(optimized_poses, args.output_file)
    print(f"Optimized poses saved to {args.output_file}")
