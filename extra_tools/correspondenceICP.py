import argparse
import numpy as np
import open3d as o3d

def load_point_cloud(file_path):
    """
    Load a point cloud from a PLY file.
    If the point cloud has no colors, a warning is printed.
    """
    pcd = o3d.io.read_point_cloud(file_path)
    if not pcd.has_colors():
        print(f"Warning: Point cloud {file_path} does not have texture (colors).")
    return pcd

def register_point_clouds(source, target, threshold):
    """
    Use ICP to register the source (transformed) point cloud to the target (reference).
    Returns the estimated transformation matrix.
    """
    init_trans = np.eye(4)
    reg = o3d.pipelines.registration.registration_icp(
        source, target, threshold, init_trans,
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    return reg.transformation

def compute_correspondences(source, target, max_distance):
    """
    For each point in the (aligned) source point cloud, find the nearest neighbor
    in the target using a KDTree. Only matches with a distance below max_distance are kept.
    Returns an array of correspondence pairs [source_idx, target_idx].
    """
    target_tree = o3d.geometry.KDTreeFlann(target)
    correspondences = []
    source_points = np.asarray(source.points)
    for i, point in enumerate(source_points):
        [k, idx, dists] = target_tree.search_knn_vector_3d(point, 1)
        if k > 0:
            distance = np.sqrt(dists[0])
            if distance < max_distance:
                correspondences.append([i, idx[0]])
    return np.array(correspondences)

def create_lineset(source, target, correspondences):
    """
    Create an Open3D LineSet connecting corresponding points between
    the source and target point clouds.
    """
    line_points = []
    lines = []
    for pair in correspondences:
        src_pt = np.asarray(source.points)[pair[0]]
        tgt_pt = np.asarray(target.points)[pair[1]]
        start_idx = len(line_points)
        line_points.append(src_pt)
        line_points.append(tgt_pt)
        lines.append([start_idx, start_idx + 1])
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.array(line_points)),
        lines=o3d.utility.Vector2iVector(np.array(lines))
    )
    # Set lines to a bright color (green) to highlight correspondences.
    line_set.colors = o3d.utility.Vector3dVector([[0, 1, 0] for _ in lines])
    return line_set

def main(args):
    # Load the reference and transformed point clouds.
    reference = load_point_cloud(args.reference)
    transformed = load_point_cloud(args.transformed)

    print("Performing ICP registration...")
    transformation = register_point_clouds(transformed, reference, args.icp_threshold)
    print("Estimated transformation:")
    print(transformation)
    
    # Apply the ICP transformation to the transformed point cloud.
    transformed.transform(transformation)
    
    # Compute correspondences between the aligned transformed point cloud and the reference.
    correspondences = compute_correspondences(transformed, reference, args.correspondence_distance)
    print(f"Found {len(correspondences)} correspondences.")
    
    # Create a lineset to show the correspondences.
    lineset = create_lineset(transformed, reference, correspondences)
    
    # Display the point clouds with their textures (original colors) and the correspondences.
    # Note: We do not override the point cloud colors so that the texture is preserved.
    o3d.visualization.draw_geometries(
        [reference, transformed, lineset],
        window_name="Textured Point Clouds with Correspondences",
        width=800,
        height=600
    )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Compute correspondences between two textured point clouds and display them with lines connecting matching points."
    )
    parser.add_argument('--reference', type=str, required=True,
                        help="Path to the reference point cloud PLY file.")
    parser.add_argument('--transformed', type=str, required=True,
                        help="Path to the transformed point cloud PLY file.")
    parser.add_argument('--icp_threshold', type=float, default=0.05,
                        help="Distance threshold for ICP registration (default: 0.05).")
    parser.add_argument('--correspondence_distance', type=float, default=0.05,
                        help="Maximum distance to accept a correspondence (default: 0.05).")
    
    args = parser.parse_args()
    main(args)
