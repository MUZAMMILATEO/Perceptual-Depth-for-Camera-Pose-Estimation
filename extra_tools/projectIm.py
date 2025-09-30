import numpy as np
import open3d as o3d
import cv2
import glob
from scipy.interpolate import griddata
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import torch

# Load 3D surface
mesh = o3d.io.read_triangle_mesh("/home/khanm/workfolder/Muzammil_SLAM/output/track2/map/VF/mesh.ply")
mesh.compute_vertex_normals()

# Extract vertices from the mesh
vertices = np.asarray(mesh.vertices)

# Load camera poses from the text file
def load_camera_poses(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()
    poses = []
    for i in range(0, len(lines), 5):
        pose = np.array([[float(val) for val in lines[i + 1].split()],
                         [float(val) for val in lines[i + 2].split()],
                         [float(val) for val in lines[i + 3].split()],
                         [float(val) for val in lines[i + 4].split()]])
        poses.append(pose)
    return poses

camera_poses = load_camera_poses("/home/khanm/workfolder/Muzammil_SLAM/output/track2/map/VF/trajectory.txt")

# Load calibration parameters (assuming they are given or known)
# Replace fx, fy, cx, cy with actual calibration parameters
fx, fy, cx, cy = 248.35719299316406, 248.35719299316406, 150.208288, 150.735811 # 300.903625, 300.903625, 75.208288, 75.735811  # Example values
intrinsic_matrix = np.array([[fx, 0, cx],
                             [0, fy, cy],
                             [0, 0, 1]])

# Load ground truth color images
image_paths = sorted(glob.glob("/home/khanm/workfolder/Muzammil_SLAM/output/track2/color/*.png"))
images = [cv2.imread(img_path) for img_path in image_paths]

# Initialize LPIPS model
lpips_model = lpips.LPIPS(net='alex')  # Use 'alex' as backbone, can also use 'vgg'

# Function to project 3D points to 2D
def project_points(points, intrinsic_matrix, extrinsic_matrix):
    points = np.hstack((points, np.ones((points.shape[0], 1))))
    projected_points = intrinsic_matrix @ extrinsic_matrix @ points.T
    projected_points = projected_points[:2] / projected_points[2]
    return projected_points.T

# Function to compute metrics
def compute_metrics(gt_image, interpolated_image):
    psnr_value = peak_signal_noise_ratio(gt_image, interpolated_image)
    ssim_value = structural_similarity(gt_image, interpolated_image, channel_axis=-1, win_size=7)
    lpips_value = lpips_model(lpips.im2tensor(gt_image), lpips.im2tensor(interpolated_image))
    return psnr_value, ssim_value, lpips_value.item()

# Lists to store metrics
psnr_values = []
ssim_values = []
lpips_values = []

set_limit = 0

# Project the 3D surface onto each 2D image, interpolate, and compute metrics
for i, (image, pose) in enumerate(zip(images, camera_poses)):

    if set_limit > 10:
        break
        
    set_limit = set_limit + 1
    
    height, width, _ = image.shape
    
    # Extract the rotation (3x3) and translation (3x1) components from the pose
    rotation = pose[:3, :3]
    translation = pose[:3, 3:]
    extrinsic_matrix = np.hstack((rotation, translation))
    
    # Project the vertices onto the image plane
    projected_points = project_points(vertices, intrinsic_matrix, extrinsic_matrix)
    
    # Filter points that are inside the image boundaries
    valid_points = [(u, v) for u, v in projected_points if 0 <= u < width and 0 <= v < height]
    
    if valid_points:
        valid_points = np.array(valid_points)
        
        # Extract colors from the GT image at the projected points
        colors = np.array([image[int(v), int(u)] for u, v in valid_points])
        
        # Prepare a grid for interpolation
        grid_x, grid_y = np.mgrid[0:width, 0:height]
        
        # Interpolate using griddata for each color channel separately
        interpolated_image = np.zeros((height, width, 3), dtype=np.uint8)
        for c in range(3):
            interpolated_channel = griddata(valid_points, colors[:, c], (grid_x, grid_y), method='linear', fill_value=0)
            interpolated_image[:, :, c] = interpolated_channel.T  # Transpose to match image orientation

        # Save the unimpainted interpolated image
        cv2.imwrite(f'/home/khanm/workfolder/Muzammil_SLAM/output/track2/inter_proj_color/unimpainted_proj_color_{i}.png', interpolated_image)

        # Inpainting to fill the border areas
        mask = (interpolated_image == 0).all(axis=2).astype(np.uint8) * 255
        inpainted_image = cv2.inpaint(interpolated_image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
        
        # Save the inpainted interpolated image
        cv2.imwrite(f'/home/khanm/workfolder/Muzammil_SLAM/output/track2/inter_proj_color_impaint/interpolated_proj_color_{i}.png', inpainted_image)
        
        # Compute and store the metrics
        psnr_value, ssim_value, lpips_value = compute_metrics(image, inpainted_image)
        psnr_values.append(psnr_value)
        ssim_values.append(ssim_value)
        lpips_values.append(lpips_value)

# Compute and print mean and variance values
mean_psnr = np.mean(psnr_values)
mean_ssim = np.mean(ssim_values)
mean_lpips = np.mean(lpips_values)

var_psnr = np.sqrt(np.var(psnr_values))
var_ssim = np.sqrt(np.var(ssim_values))
var_lpips = np.sqrt(np.var(lpips_values))

print(f'Mean PSNR: {mean_psnr:.2f}, Variance: {var_psnr:.2f}')
print(f'Mean SSIM: {mean_ssim:.4f}, Variance: {var_ssim:.4f}')
print(f'Mean LPIPS: {mean_lpips:.4f}, Variance: {var_lpips:.4f}')

cv2.destroyAllWindows()
