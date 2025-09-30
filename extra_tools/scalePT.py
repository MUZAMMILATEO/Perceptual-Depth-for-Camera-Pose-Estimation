#!/usr/bin/env python3
import open3d as o3d
import argparse

def scale_point_cloud(input_file, output_file, scale_factor):
    # Load the input point cloud
    pcd = o3d.io.read_point_cloud(input_file)
    print(f"Loaded point cloud from {input_file} with {len(pcd.points)} points.")

    # Scale the point cloud about its center
    pcd.scale(scale_factor, center=pcd.get_center())
    print(f"Scaled the point cloud by a factor of {scale_factor}.")

    # Save the scaled point cloud
    o3d.io.write_point_cloud(output_file, pcd)
    print(f"Saved scaled point cloud to {output_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a point cloud from mm to m by scaling.")
    parser.add_argument("--input", required=True, help="Path to the input point cloud file (e.g., PLY)")
    parser.add_argument("--output", required=True, help="Path for the output scaled point cloud file (e.g., PLY)")
    # Default scale factor 0.001 converts mm to m
    parser.add_argument("--scale", type=float, default=0.001, help="Scaling factor (default: 0.001 to convert mm to m)")
    args = parser.parse_args()

    scale_point_cloud(args.input, args.output, args.scale)
