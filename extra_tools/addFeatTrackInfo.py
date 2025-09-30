import os
import re

# Define the file paths
pseudo_COLMAP = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0/"
pseudo_COLMAP_out = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0_test/"
featmap_file = pseudo_COLMAP + "featmap_output.txt"
points3d_file = pseudo_COLMAP + "points3D.txt"
output_file = pseudo_COLMAP_out + "updated_points3D.txt"

# Load the featmap data
def load_featmap(file_path):
    featmap_data = []
    with open(file_path, "r") as file:
        for line in file:
            if not line.startswith("#") and line.strip():
                # Parse the line as a list of float values
                featmap_data.append([float(value) for value in line.split(",")])
    return featmap_data

# Load the points3D data
def load_points3d(file_path):
    points3d_data = []
    with open(file_path, "r") as file:
        for line in file:
            if not line.startswith("#") and line.strip():
                parts = re.split(r"\s+", line.strip())
                points3d_data.append(parts)
    return points3d_data

def update_points3d(points3d, featmap):
    updated_points3d = []
    for point in points3d:
        # Parse the 3D coordinates from points3D
        point_coords = list(map(float, point[1:4]))

        # Check for correspondence in featmap
        for feat in featmap:
            if point_coords == feat[:3]:
                # Append correspondence details
                correspondences = []
                for frame_idx in range(6, len(feat), 2):
                    # Ensure we don't access out-of-range indices
                    if frame_idx + 1 < len(feat):
                        frame = int(feat[frame_idx])
                        point_idx = int(feat[frame_idx + 1])
                        correspondences.append(f"{frame} 1 {point_idx} 1")
                    else:
                        print(f"Warning: Skipping incomplete feature data: {feat}")
                        break

                updated_line = " ".join(point[:7] + ["0.0"] + correspondences)
                updated_points3d.append(updated_line)
                break
        else:
            # If no correspondence, keep the line as it is
            updated_points3d.append(" ".join(point))

    return updated_points3d


# Write the updated points3D to a file
def write_updated_points3d(file_path, updated_points3d):
    with open(file_path, "w") as file:
        for line in updated_points3d:
            file.write(line + "\n")

# Main processing
featmap_data = load_featmap(featmap_file)
points3d_data = load_points3d(points3d_file)
updated_points3d = update_points3d(points3d_data, featmap_data)
write_updated_points3d(output_file, updated_points3d)

print(f"Updated points3D data written to {output_file}")
