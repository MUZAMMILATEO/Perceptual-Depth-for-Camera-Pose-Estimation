import os
import struct
import numpy as np

# Utility function to write binary file
def write_binary(file_path, data):
    with open(file_path, "wb") as f:
        f.write(data)

# Convert cameras.txt to cameras.bin
def convert_cameras_txt_to_bin(txt_path, bin_path):
    with open(txt_path, "r") as f:
        lines = f.readlines()

    binary_data = b""
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue

        parts = line.split()
        camera_id = int(parts[0])
        model = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = list(map(float, parts[4:]))

        # Model conversion (PINHOLE = 1)
        model_id = 1 if model == "PINHOLE" else -1  # Add other models as needed

        binary_data += struct.pack("i", camera_id)
        binary_data += struct.pack("i", model_id)
        binary_data += struct.pack("ii", width, height)
        binary_data += struct.pack(f"{len(params)}d", *params)

    write_binary(bin_path, binary_data)

# Convert images.txt to images.bin
def convert_images_txt_to_bin(txt_path, bin_path):
    with open(txt_path, "r") as f:
        lines = f.readlines()

    binary_data = b""
    i = 0
    while i < len(lines):
        # Process the first line (image data)
        line = lines[i].strip()
        if line.startswith("#") or not line:
            # Skip comments or empty lines
            i += 1
            continue

        parts = line.split()
        if len(parts) < 10:
            print(f"Skipping malformed line: {line}")
            i += 2  # Skip both lines for this image
            continue

        try:
            image_id = int(parts[0])
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            camera_id = int(parts[8])
            name = parts[9]

            # Pack the image data into binary format
            binary_data += struct.pack("i", image_id)
            binary_data += struct.pack("4d", qw, qx, qy, qz)
            binary_data += struct.pack("3d", tx, ty, tz)
            binary_data += struct.pack("i", camera_id)
            binary_data += struct.pack(f"{len(name)}s", name.encode())
        except Exception as e:
            print(f"Error processing line: {line}\n{e}")
            i += 2  # Skip both lines for this image
            continue

        # Skip the second line (POINTS2D)
        if i + 1 < len(lines):
            i += 2  # Move to the next image entry
        else:
            i += 1  # Handle cases with a missing second line

    # Write the binary data to file
    write_binary(bin_path, binary_data)


# Convert points3D.txt to points3D.bin
def convert_points3D_txt_to_bin(txt_path, bin_path):
    with open(txt_path, "r") as f:
        lines = f.readlines()

    binary_data = b""
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue

        parts = line.split()
        point_id = int(parts[0])
        x, y, z = map(float, parts[1:4])
        r, g, b = map(int, parts[4:7])
        error = float(parts[7])
        track_data = list(map(int, parts[8:]))

        binary_data += struct.pack("Q", point_id)
        binary_data += struct.pack("3d", x, y, z)
        binary_data += struct.pack("3B", r, g, b)
        binary_data += struct.pack("d", error)
        binary_data += struct.pack("i", len(track_data) // 2)
        for i in range(0, len(track_data), 2):
            binary_data += struct.pack("2i", track_data[i], track_data[i + 1])

    write_binary(bin_path, binary_data)

# Main conversion function
def convert_colmap_txt_to_bin(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    # File paths
    cameras_txt = os.path.join(input_folder, "cameras.txt")
    images_txt = os.path.join(input_folder, "images.txt")
    points3D_txt = os.path.join(input_folder, "points3D.txt")

    cameras_bin = os.path.join(output_folder, "cameras.bin")
    images_bin = os.path.join(output_folder, "images.bin")
    points3D_bin = os.path.join(output_folder, "points3D.bin")

    # Convert files
    print("Converting cameras.txt to cameras.bin...")
    convert_cameras_txt_to_bin(cameras_txt, cameras_bin)

    print("Converting images.txt to images.bin...")
    convert_images_txt_to_bin(images_txt, images_bin)

    print("Converting points3D.txt to points3D.bin...")
    convert_points3D_txt_to_bin(points3D_txt, points3D_bin)

    print("Conversion complete.")

# Example usage
input_folder = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0/"
output_folder = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0_bin/"
convert_colmap_txt_to_bin(input_folder, output_folder)
