import argparse
import open3d as o3d
import numpy as np

def compute_cloud_resolution(pcd):
    """
    Compute an approximate resolution of the point cloud,
    defined as the mean distance to the nearest neighbor over a subset of points.
    """
    pts = np.asarray(pcd.points)
    if pts.shape[0] < 2:
        return 0.0
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    distances = []
    # Use up to 1000 random points to estimate resolution
    num_samples = min(1000, pts.shape[0])
    for i in range(num_samples):
        [_, idx, dists] = pcd_tree.search_knn_vector_3d(pcd.points[i], 2)
        if len(dists) >= 2:
            distances.append(np.sqrt(dists[1]))  # the first distance is zero (the point itself)
    if len(distances) == 0:
        return 0.0
    return np.mean(distances)

def main(args):
    # Load the input point cloud from a PLY file.
    pcd = o3d.io.read_point_cloud(args.input_ply)
    if len(pcd.points) == 0:
        print("Error: Could not load point cloud from", args.input_ply)
        return
    
    # Compute an estimated resolution (scale) of the point cloud.
    resolution = compute_cloud_resolution(pcd)
    print("Computed point cloud resolution: {:.6f}".format(resolution))
    
    # Set ISS keypoint detector parameters based on the resolution.
    # These parameters might need tuning depending on your data.
    salient_radius = 6 * resolution
    non_max_radius = 4 * resolution
    gamma_21 = 0.975
    gamma_32 = 0.975
    min_neighbors = 5

    # Compute ISS keypoints.
    keypoints = o3d.geometry.keypoint.compute_iss_keypoints(
        pcd,
        salient_radius=salient_radius,
        non_max_radius=non_max_radius,
        gamma_21=gamma_21,
        gamma_32=gamma_32,
        min_neighbors=min_neighbors
    )
    
    print("Detected {} keypoints.".format(len(keypoints.points)))
    
    # Visualize the results:
    # Color the original point cloud in a uniform gray.
    pcd.paint_uniform_color([0.5, 0.5, 0.5])
    # Color the keypoints in red.
    keypoints.paint_uniform_color([1.0, 0.0, 0.0])
    
    # Display both geometries together.
    o3d.visualization.draw_geometries(
        [pcd, keypoints],
        window_name="Point Cloud with Keypoints",
        width=800,
        height=600
    )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Compute ISS keypoints from a 3D point cloud and display them."
    )
    parser.add_argument('--input_ply', type=str, required=True,
                        help='Path to the input point cloud PLY file.')
    
    args = parser.parse_args()
    main(args)
