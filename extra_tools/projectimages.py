import open3d as o3d
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

def load_ply(file_path):
    mesh = o3d.io.read_triangle_mesh(file_path)
    if not mesh.has_triangles():
        print("Mesh has no triangles!")
    mesh.compute_vertex_normals()
    return mesh

def load_poses(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()

    poses = []
    i = 0
    while i < len(lines):
        if lines[i].strip().count(' ') == 2:
            i += 1
            pose = []
            for _ in range(4):
                pose.append([float(x) for x in lines[i].strip().split()])
                i += 1
            poses.append(np.array(pose))
        else:
            i += 1

    return poses

def load_ground_truth_poses(folder_path):
    poses = []
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.txt')])
    for file in files:
        file_path = os.path.join(folder_path, file)
        pose = []
        with open(file_path, 'r') as f:
            for _ in range(4):
                pose.append([float(x) for x in f.readline().strip().split()])
        poses.append(np.array(pose))
    return poses

def adjust_ground_truth_poses(gt_poses, scale_factor=1.0):
    for pose in gt_poses:
        pose[:3, 3] /= scale_factor

    first_pose_inv = np.linalg.inv(gt_poses[0])
    adjusted_poses = [first_pose_inv @ pose for pose in gt_poses]

    return adjusted_poses

def setup_camera(intrinsic_params, extrinsic_params):
    intrinsic = o3d.camera.PinholeCameraIntrinsic()
    intrinsic.set_intrinsics(
        width=intrinsic_params['width'],
        height=intrinsic_params['height'],
        fx=intrinsic_params['fx'],
        fy=intrinsic_params['fy'],
        cx=intrinsic_params['cx'],
        cy=intrinsic_params['cy']
    )
    extrinsic = np.linalg.inv(extrinsic_params)  # Convert to camera pose
    return intrinsic, extrinsic

def render_image(mesh, intrinsic, extrinsic):
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=intrinsic.width, height=intrinsic.height)
    vis.add_geometry(mesh)
    ctr = vis.get_view_control()
    param = o3d.camera.PinholeCameraParameters()
    param.intrinsic = intrinsic
    param.extrinsic = extrinsic
    ctr.convert_from_pinhole_camera_parameters(param)
    vis.poll_events()
    vis.update_renderer()
    image = vis.capture_screen_float_buffer(do_render=True)
    vis.destroy_window()
    return np.asarray(image)

def compute_psnr(original_image, rendered_image):
    mse = np.mean((original_image - rendered_image) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 1.0  # As the images are in float [0,1]
    psnr = 10 * np.log10(PIXEL_MAX ** 2 / mse)
    return psnr

def visualize_poses(mesh, estimated_poses, ground_truth_poses, intrinsic_params, proportion=0.1):
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.add_geometry(mesh)

    intrinsic = o3d.camera.PinholeCameraIntrinsic()
    intrinsic.set_intrinsics(
        width=intrinsic_params['width'],
        height=intrinsic_params['height'],
        fx=intrinsic_params['fx'],
        fy=intrinsic_params['fy'],
        cx=intrinsic_params['cx'],
        cy=intrinsic_params['cy']
    )

    num_poses = len(estimated_poses)
    step = max(1, int(num_poses * proportion))

    for i in range(0, num_poses, step):
        est_pose = estimated_poses[i]
        gt_pose = ground_truth_poses[i]

        camera_est = o3d.geometry.LineSet.create_camera_visualization(
            intrinsic, est_pose, scale=0.1
        )
        camera_est.paint_uniform_color([1, 0, 0])  # Red for estimated poses
        vis.add_geometry(camera_est)

        camera_gt = o3d.geometry.LineSet.create_camera_visualization(
            intrinsic, gt_pose, scale=0.1
        )
        camera_gt.paint_uniform_color([0, 1, 0])  # Green for ground truth poses
        vis.add_geometry(camera_gt)

    vis.run()
    vis.destroy_window()

# Paths to files
ply_file_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track2/map/VF_Scaled/mesh.ply'
estimated_poses_file_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track2/map/VF_Scaled/trajectory.txt'
ground_truth_poses_folder_path = '/home/khanm/workfolder/Muzammil_SLAM/output/track2/pose/'
ground_truth_images_folder = '/home/khanm/workfolder/Muzammil_SLAM/output/track2/color/'

intrinsic_params = {
    'width': 240,
    'height': 220,
    'fx': 258.4922,
    'fy': 258.4922,
    'cx': 150.208288,
    'cy': 150.735811
}

scale_factor = 1100

# Load mesh and camera poses
print("Loading mesh...")
mesh = load_ply(ply_file_path)
if not mesh:
    print("Failed to load mesh.")

print("Loading estimated poses...")
estimated_poses = load_poses(estimated_poses_file_path)

print("Loading ground truth poses...")
ground_truth_poses = load_ground_truth_poses(ground_truth_poses_folder_path)

# Adjust ground truth poses to start from the identity pose
ground_truth_poses = adjust_ground_truth_poses(ground_truth_poses, scale_factor)

# Visualize estimated and ground truth poses
print("Visualizing poses...")
visualize_poses(mesh, estimated_poses, ground_truth_poses, intrinsic_params, proportion=0.2)

# Process each image and compute PSNR
psnr_values = []
image_files = sorted(os.listdir(ground_truth_images_folder))
for i, image_file in enumerate(image_files):
    original_image_path = os.path.join(ground_truth_images_folder, image_file)
    original_image = cv2.imread(original_image_path, cv2.IMREAD_GRAYSCALE) / 255.0

    if i >= len(estimated_poses):
        print(f"Not enough camera poses for frame {i+1}.")
        break
    
    intrinsic, extrinsic = setup_camera(intrinsic_params, estimated_poses[i])
    rendered_image = render_image(mesh, intrinsic, extrinsic)
    
    if rendered_image.size == 0:
        print(f"Rendered image for frame {i+1} is empty.")
        continue

    print(f"Rendered image for frame {i+1} shape: {rendered_image.shape}")

    # Resize rendered image to match the dimensions of the original image
    rendered_image_resized = cv2.resize(rendered_image, (original_image.shape[1], original_image.shape[0]))
    
    # Convert rendered image to grayscale if it is in RGB
    if rendered_image_resized.ndim == 3 and rendered_image_resized.shape[2] == 3:
        rendered_image_resized = cv2.cvtColor((rendered_image_resized * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0

    psnr_value = compute_psnr(original_image, rendered_image_resized)
    psnr_values.append(psnr_value)
    print(f'Image {i+1}: PSNR = {psnr_value:.2f} dB')

    # Display the original and rendered images for comparison
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title(f'Original Image {i+1}')
    plt.imshow(original_image, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title(f'Rendered Image {i+1}')
    plt.imshow(rendered_image_resized, cmap='gray')
    plt.axis('off')

    plt.show()

if psnr_values:
    average_psnr = np.mean(psnr_values)
else:
    average_psnr = float('nan')

print(f'Average PSNR: {average_psnr:.2f} dB')
