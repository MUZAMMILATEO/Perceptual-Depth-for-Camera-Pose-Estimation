import argparse
from pathlib import Path
import pickle
import time
from typing import Dict, List
import os
import sys

from PIL import Image
import cv2 as cv
import math
import kornia
from logzero import logger
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from tools.data_loader import scene_loader
from tools.optimization.frame import create_frame
from tools.optimization.RTDL import RTDL
from tools.optimization.utils_frame import synthetise_image_and_error
from tools.utils.file import list_files
from tools.utils.image.convertions import (
    numpy_array_to_pilimage,
    pilimage_to_numpy_array,
)
from tools.utils.image.pilimage import (
    pilimage_h_concat,
    pilimage_rgb_to_bgr,
    pilimage_v_concat,
)
from tools.utils.depth import depth_to_color
from tools.utils.LineMesh import LineMesh

def parse_args() -> argparse.Namespace:
    """Returns the ArgumentParser of this algorithm.

    Returns:
        argparse.Namespace -- Arguments
    """
    parser = argparse.ArgumentParser(
        description="Shows the images from input Dataset"
    )
    parser.add_argument(
        "-i",
        "--input_root_directory",
        type=str,
        required=True,
        help="Root directory where scans are find.",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="cpu",
        help="Device in where to run the optimization E.G. cpu, cuda:0, cuda:1",
    )
    parser.add_argument(
        "-fr",
        "--ratio_frame_keyframe",
        type=int,
        default=2,
        help="Number of frames until a new keyframes.",
    )
    parser.add_argument(
        "-s",
        "--start_scene",
        type=int,
        default=0,
        help="Select the start scene",
    )
    parser.add_argument(
        "-o",
        "--folder_output",
        type=str,
        default="results",
        help="Folder where odometries are saved.",
    )
    parser.add_argument(
        "-st",
        "--scales_tracking",
        type=int,
        default=2,
        help="Number of floors of the pyramid.",
    )
    parser.add_argument(
        "--ema_scaling_factor",
        type=float,
        default=0.02,
        help="Scaling factor for EMA calculation.",
    )

    return parser.parse_args()


def main():
    terminate_frame = 0
    args = parse_args()
    device_name = args.device
    list_scenes = list_files(args.input_root_directory)
    done = False
    scene_number = args.start_scene
    frame_number = 0
    scene_info = None
    vis_depth = o3d.visualization.Visualizer()
    vis_3d = o3d.visualization.Visualizer()
    vis_3d.create_window("MK-Net-3D", 1920 // 2, 1080 // 2)
    vis_depth.create_window("Depth", 256, 192, visible=False)
    estimated_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.0075)
    estimated_pose = np.eye(4)
    smoothed_pose_0 = np.eye(4)
    smoothed_pose_1 = np.eye(4)
    ema_scale = args.ema_scaling_factor
    automode = False
    extract  = True                                                                  # Extract intrinsics from k_depth
    
    pseudo_COLMAP = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/colmap/sparse/0/"
    cameras_file = pseudo_COLMAP + "cameras.txt"
    images_file = pseudo_COLMAP + "images.txt"
    points3D_file = pseudo_COLMAP + "points3D.txt"
    feature_track_file = pseudo_COLMAP + "featmap_output.txt"
    save_tracking = True                                                             # False is feature tracking is not required to be reviewed

    pe = RTDL()

    keyframe_image = []
    keyframe_depth_image = []
    poses_register = dict()
    poses_register["scene_info"] = []
    poses_register["frame_number"] = []
    poses_register["estimated_pose"] = []
    
    images_names = dict()
    images_names["image_names"] = []                                                 # To save COLAMP images.txt file
    
    folder_to_save_results = Path(args.folder_output)
    if not (folder_to_save_results.exists()):
        folder_to_save_results.mkdir(parents=True, exist_ok=True)
    output_path = folder_to_save_results / (time.strftime("%Y%m%d-%H%M%S") + ".pkl")
    scales = args.scales_tracking

    while not done:
        begin = time.time()

        # -- Load info for the scene if it has not been loaded yet.
        if scene_info is None:
            logger.info("Reseting scene.")
            scene = args.input_root_directory #list_scenes[scene_number]
            print('^*^*^*^*^*^*^*^*^*^*^*^*^*')
            print(scene)
            print('^*^*^*^*^*^*^*^*^*^*^*^*^*')
            scene_info = scene_loader.load_scene_files(scene)
            frame_number = 0
            points = [np.array([0, 0, 0])]
            vis_3d.clear_geometries()
            vis_depth.clear_geometries()
            vis_3d.add_geometry(estimated_frame)

        # Get current camera
        ctr = vis_3d.get_view_control()
        cam = ctr.convert_to_pinhole_camera_parameters()

        # -- Open pose
        estimated_frame.transform(np.linalg.inv(estimated_pose))

        # -- Open data
        (
            rgb_image_registered,
            depth_np,
            mask_np,
            k_depth,
            h_d,
            w_d,
        ) = frame_loader(scene_info, frame_number)
        
        if extract:
            # Extract intrinsics from k_depth
            k_depth_squeezed = k_depth.squeeze(0)  # Now k_depth_squeezed will have shape (3, 3)
            print(f"k_depth is as follows: {k_depth}")
            fx, fy = k_depth_squeezed[0, 0].item(), k_depth_squeezed[1, 1].item()
            cx, cy = k_depth_squeezed[0, 2].item(), k_depth_squeezed[1, 2].item()

            # Write to cameras.txt
            write_cameras_txt(cameras_file, w_d, h_d, fx, fy, cx, cy)
            extract = False

        depth_image = numpy_array_to_pilimage(
            (
                depth_to_color(
                    depth_np,
                    cmap="jet",
                    max_depth=np.max(depth_np),
                    min_depth=np.min(depth_np),
                )
            ).astype(np.uint8)
        )
        
        color = pilimage_to_numpy_array(rgb_image_registered)

        gray = cv.cvtColor(
            pilimage_to_numpy_array(rgb_image_registered), cv.COLOR_BGR2GRAY
        )
        
        mask = mask_np

        # Scale factor for depth maps
        scale_factor = 1.0 #0.25  # Example scale factor, adjust as needed
        
        new_frame = create_frame(
            c_pose_w=np.linalg.inv(estimated_pose),
            c_pose_w_gt=None,
            color_image=color,
            gray_image=gray,
            mask_image=mask,                                              # Bijgewerkte lijn
            rgbimage=None,
            depth=depth_np, #* scale_factor,  # Scale down the depth map
            k=k_depth.numpy().reshape(3, 3),
            idx=frame_number,
            ref_camera=(frame_number == 0),
            scales=scales,
            code_size=128,
            device_name=device_name,
            uncertainty=None,
        )

        # Keyframe updating
        if frame_number == 0:
            new_frame.modify_pose(c_pose_w=np.linalg.inv(np.eye(4)))
            cam.extrinsic = np.eye(4)

        if frame_number % args.ratio_frame_keyframe == 0:
            logger.info("KEYFRAME INSERTED")
            new_frame_ = create_frame(
                c_pose_w=new_frame.c_pose_w,
                c_pose_w_gt=None,
                color_image=color,
                gray_image=gray,
                mask_image=mask,                                         # Bijgewerkte lijn
                rgbimage=None,
                depth=depth_np, #* scale_factor,  # Scale down the depth map
                k=k_depth.numpy().reshape(3, 3),
                idx=frame_number,
                ref_camera=True,
                scales=1,
                code_size=128,
                device_name=device_name,
                uncertainty=None,
            )
            if not (frame_number == 0):
                pe.run(new_frame_, frame_number, rgb_image_registered, True)                                  # Als dit niet het eerste sleutelframe is, voer dan een pose-schatting
                                                                          # uit op het referentiesleutelframe
            pe.set_ref_keyframe(new_frame_)                               # Stel een referentiesleutelframe in om bij te houden
            ref_kf = pe.reference_keyframe                  
            keyframe_image = rgb_image_registered.copy()
            keyframe_depth_image = depth_image.copy()
            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(      # Maak een RGBD-afbeelding van een kleurenafbeelding en een
                o3d.geometry.Image(                                               # bijbehorend dieptebeeld
                    cv.cvtColor(
                        pilimage_to_numpy_array(keyframe_image), cv.COLOR_BGR2RGB
                    )
                ),
                o3d.geometry.Image(depth_np * 1000),  # Scale down the depth map
                convert_rgb_to_intensity=False,
            )

            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                w_d,
                h_d,
                k_depth[0, 0, 0],  # fx
                k_depth[0, 1, 1],  # fy
                k_depth[0, 0, 2],  # cx
                k_depth[0, 1, 2],  # cy
            )
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
                rgbd_image, intrinsic, new_frame.c_pose_w,
            )
            
            # Extract points and colors from the point cloud
            points3D_0 = pcd.points
            colors3D_0 = pcd.colors
            
            points3D = np.copy(np.asarray(points3D_0))
            colors3D = np.copy(np.asarray(colors3D_0))
            
            
            points3D, colors3D, indices3D = sample_points_from_pointcloud(points3D, colors3D, num_samples=1000, subset_size=10000)
            print(f"temp sampling finished and length {len(points3D)}")
            # Parameters
            neighborhood_radius = 0.05  # Define the radius of the spherical neighborhood
            distance_threshold = 0.02  # Threshold to consider a point as matched
            N = 250  # Total number of points to track
            
            # Create featmapFull for the current frame
            pixel_locations = np.array(project_points_to_pixels(points3D, k_depth_squeezed, w_d, h_d))  # Project 3D points to pixel locations
            featmapFull = [(*points3D[i], *colors3D[i], frame_number, *pixel_locations[i]) for i in range(len(points3D))]
            
            # Initialize featmap for the first point cloud
            if frame_number == 0:
                # Randomly sample N points and initialize featmap
                points3D, colors3D, indices3D = sample_points_from_pointcloud(points3D, colors3D, num_samples=1000, subset_size=N)
                featmap = [featmapFull[i] for i in indices3D]  # Directly use featmapFull for sampling
                write_points3D_txt(points3D_file, points3D, colors3D)
            else:
                matched_points = []
                unmatched_indices = set(range(len(points3D)))

                for feat in featmap:
                    feat_point = np.array(feat[:3])  # 3D coordinates of the point in featmap
        
                    # Find points within the spherical neighborhood
                    distances = np.linalg.norm(points3D - feat_point, axis=1)
                    neighborhood_indices = np.where(distances <= neighborhood_radius)[0]

                    # Find the closest point within the neighborhood
                    if len(neighborhood_indices) > 0:
                        closest_idx = neighborhood_indices[np.argmin(distances[neighborhood_indices])]
                        closest_distance = distances[closest_idx]
            
                        if closest_distance <= distance_threshold:
                            matched_point = (*feat, frame_number, *pixel_locations[closest_idx])
                            matched_points.append(matched_point)
                            unmatched_indices.discard(closest_idx)  # Mark point as matched
                        else:
                            matched_point = (*feat, )
                            matched_points.append(matched_point)

                # Update featmap with matched points
                featmap = matched_points

                # Add randomly sampled points to maintain total count of N points
                unmatched_indices = np.array(list(unmatched_indices))  # Convert to NumPy array
                print(f"length of points3D is {len(points3D)}")
                points3D = points3D[unmatched_indices]
                print(f"length of points3D is {len(points3D)}")
                colors3D = colors3D[unmatched_indices]
                pixel_locations = pixel_locations[unmatched_indices]
                
                num_new_samples = N # - len(matched_points)
                print(f"num_new_samples is {num_new_samples}")
    
                if num_new_samples > 0:
                    points3D_, colors3D_, indices3D = sample_points_from_pointcloud(points3D, colors3D, num_samples=1000, subset_size=num_new_samples)
                    new_points = [(*points3D[i], *colors3D[i], frame_number, *pixel_locations[i]) for i in indices3D]
                    featmap.extend(new_points)
                    
                if save_tracking:
                    write_featmap_to_txt(featmap, feature_track_file)
                    
                write_points3D_txt(points3D_file, points3D_, colors3D_)

            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            # Sample points and corresponding colors
            # points3D, colors3D, indices3D = sample_points_from_pointcloud(points3D, colors3D, num_samples=1000, subset_size=1000)
            
        

            # Write to points3D.txt
            # write_points3D_txt(points3D_file, points3D, colors3D)
            
            
            
            # save_path_npy = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/pm_npy/"
            # save_path_png = "/home/khanm/workfolder/Muzammil_SLAM_pointmap/output/track2/pm_rgb/"
            # save_point_maps(pcd, save_path_npy, save_path_png, width=280, height=240, frame_number=new_frame_.idx, c_pose_w=new_frame.c_pose_w)
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            
            # Rotate the point cloud 180 degrees around the x-axis to flip it upside down
            rotation_matrix = np.eye(4)
            # rotation_matrix[1, 1] = -1#-1
            # rotation_matrix[2, 2] = -1#-1
            # rotation_matrix[2, 2] = -1#-1
            pcd.transform(rotation_matrix)
            
            # For a lateral view, set lateral_view to True
            lateral_view = False
            
            if lateral_view == True:
                # Apply an additional 90-degree rotation around the y-axis
                rotation_90_y = np.eye(4)
                theta = np.pi / 2  # 90 degrees in radians
                rotation_90_y[0, 0] = np.cos(theta)
                rotation_90_y[0, 2] = np.sin(theta)
                rotation_90_y[2, 0] = -np.sin(theta)
                rotation_90_y[2, 2] = np.cos(theta)
            
                pcd.transform(rotation_90_y)

            # Scale adjustment
            scale_factor = 1.0 #0.25  # Example scale factor, adjust as needed
            pcd.scale(scale_factor, center=(0, 0, 0))
            
            # Scale down the translation component of the camera pose
            translation = new_frame.c_pose_w[:3, 3]
            scale_factor =  1.0 # Adjust as needed
            scaled_translation = translation * scale_factor
            new_frame.c_pose_w[:3, 3] = scaled_translation
            scaled_rotation = cv.Rodrigues(cv.Rodrigues(new_frame.c_pose_w[:3, :3])[0] * scale_factor)[0]
            new_frame.c_pose_w[:3, :3] = scaled_rotation

            vis_3d.add_geometry(pcd)

        else:
            pe.run(new_frame, frame_number, rgb_image_registered, True)
            
            # Scale down the translation component of the camera pose
            translation = new_frame.c_pose_w[:3, 3]
            scale_factor =  1.0  # Adjust as needed
            scaled_translation = translation * scale_factor
            new_frame.c_pose_w[:3, 3] = scaled_translation
            scaled_rotation = cv.Rodrigues(cv.Rodrigues(new_frame.c_pose_w[:3, :3])[0] * scale_factor)[0]
            new_frame.c_pose_w[:3, :3] = scaled_rotation
            
            ref_kf = pe.reference_keyframe

        end = time.time()
        time_one_image = round((end - begin) * 1000)
        print("   Computing time {}ms".format(time_one_image))

        (error_np, synthetic_image_np) = synthetise_image_and_error(
            i_pose_w=ref_kf.c_pose_w_tc,
            depth_ref=ref_kf.depth,
            k_ref=ref_kf.k_tc,
            j_pose_w=new_frame.c_pose_w_tc,
            k_target=new_frame.pyr_k_tc[0],
            gray_ref=ref_kf.gray_tc,
            gray_target=new_frame.pyr_gray_tc[0],
        )

        error = numpy_array_to_pilimage(
            (
                depth_to_color(
                    error_np,
                    cmap="jet",
                    max_depth=np.max(error_np),
                    min_depth=np.min(error_np),
                )
            ).astype(np.uint8)
        )

        synthetic_image = numpy_array_to_pilimage(synthetic_image_np)

        frame = pilimage_v_concat(
            [
                pilimage_h_concat(
                    [keyframe_image.resize((round(1920/5), round(h_d*(1920/5)/w_d)), resample=Image.BILINEAR),
                     keyframe_depth_image.resize((round(1920/5), round(h_d*(1920/5)/w_d)), resample=Image.BILINEAR),
                     rgb_image_registered.resize((round(1920/5), round(h_d*(1920/5)/w_d)), resample=Image.BILINEAR),
                     synthetic_image.resize((round(1920/5), round(h_d*(1920/5)/w_d)), resample=Image.BILINEAR),
                     error.resize((round(1920/5), round(h_d*(1920/5)/w_d)), resample=Image.BILINEAR)]
                ),
            ]
        )

        estimated_pose = np.linalg.inv(new_frame.c_pose_w)
        estimated_frame.transform(estimated_pose)
        vis_3d.update_geometry(estimated_frame)

        if frame_number > 0:
            translation = estimated_pose[:, 3]
            new_point = translation[:3]

            # Convert the new point to homogeneous coordinates (x, y, z, 1)
            # new_point_homogeneous = np.append(new_point, 1)

            # Apply the same rotation matrix used for the point cloud (180 degrees around the x-axis)
            # rotation_matrix = np.eye(4)
            # rotation_matrix[1, 1] = -1  # Invert Y axis
            # rotation_matrix[2, 2] = -1  # Invert Z axis

            # Multiply the new point by the rotation matrix
            # new_point_rotated = np.dot(rotation_matrix, new_point_homogeneous)[:3]

            # Add the rotated point to the trajectory points list
            # points.append(new_point_rotated)
            points.append(new_point)
      
            # Create and add the trajectory line mesh
            line_mesh = LineMesh(points, radius=0.0005)
            line_mesh_geoms = line_mesh.cylinder_segments
            vis_3d.add_geometry(*line_mesh_geoms)

            # Remove the first point in the list to keep the trajectory length manageable
            del points[0]

        logger.info(
            f"frame {frame_number:d}"
        )
        logger.info(f"")
        
        print(f"The current pose is new_frame.c_pose_w: {new_frame.c_pose_w}")
        
        if frame_number == 1:
            smoothed_pose_1 = new_frame.c_pose_w
        
        if frame_number > 1:  # Only smooth after the first frame
            
            
            smoothed_pose = ema_update(new_frame.c_pose_w, smoothed_pose_1, smoothed_pose_0, ema_scale, frame_num=new_frame.idx)
            smoothed_pose_0 = smoothed_pose_1
            smoothed_pose_1 = smoothed_pose
            new_frame.c_pose_w = smoothed_pose_1

        poses_register["scene_info"].append(scene_info)
        poses_register["frame_number"].append(frame_number)
        poses_register["estimated_pose"].append(new_frame.c_pose_w.copy())
        
        # Write images.txt
        image_name = f"{frame_number:06d}.png"
        images_names["image_names"].append(image_name)
        write_images_txt(images_file, poses_register["estimated_pose"], images_names["image_names"], camera_id = 1)

        a_file = open(str(output_path), "wb")
        pickle.dump(poses_register, a_file)
        a_file.close()

        camera_ = o3d.camera.PinholeCameraParameters()
        camera_.intrinsic = cam.intrinsic
        # camera_.extrinsic = cam.extrinsic
        # ctr.convert_from_pinhole_camera_parameters(camera_)
        
        esrimated_pose_offset = estimated_pose.copy()
        esrimated_pose_offset[:3,3] += np.array([0.0, 0.0, -0.05])
        camera_.extrinsic = np.linalg.inv(esrimated_pose_offset)
        ctr.convert_from_pinhole_camera_parameters(camera_, allow_arbitrary=True)
        
        
        cv.imshow("CAMERA WINDOW", pilimage_to_numpy_array(frame))

        while cv.getWindowProperty("CAMERA WINDOW", 0) >= 0:

            vis_3d.poll_events()
            vis_3d.update_renderer()
            key = cv.waitKey(1) & 0xFF
            if automode:
                if key == ord("s"):
                    automode = False
                frame_number = (frame_number + 1) % len(scene_info["list_color_images"])
                break
            if key == ord("a"):
                automode = True
                logger.info(help_functions()[chr(key)])
                frame_number = (frame_number + 1) % len(scene_info["list_color_images"])
                break
            if key == ord("n"):
                logger.info(help_functions()[chr(key)])
                frame_number = (frame_number + 1) % len(scene_info["list_color_images"])
                break
            if key == ord("j"):
                logger.info(help_functions()[chr(key)])
                frame_number = (frame_number + 10) % len(
                    scene_info["list_color_images"]
                )
                break
            elif key == ord("p"):
                logger.info(help_functions()[chr(key)])
                frame_number = frame_number - 1
                if frame_number < 0:
                    frame_number = len(scene_info["list_color_images"]) - 1
                break
            elif key == ord(" "):
                logger.info(help_functions()[chr(key)])
                scene_number = (scene_number + 1) % len(list_scenes)
                pe = RTDL()
                frame_number = 0
                scene_info = None
                break
            elif key == ord("\x08"):
                logger.info(help_functions()[chr(key)])
                scene_number = scene_number - 1
                pe = RTDL()
                if scene_number < 0:
                    scene_number = len(list_scenes) - 1
                frame_number = 0
                scene_info = None
                break
            elif key == ord("h"):
                logger.info(help_functions()[chr(key)])
                print_help()
            elif key == ord("q"):
                logger.info(help_functions()[chr(key)])
                done = True
                vis_3d.destroy_window()
                vis_depth.destroy_window()
                break
            elif key != 255:
                logger.info(f"Unkown command, {chr(key)}")
                print("Use 'h' to print help and 'q' to quit.")

        if terminate_frame == (len(scene_info["list_color_images"])-1):
            done = True
            vis_3d.destroy_window()
            vis_depth.destroy_window()
            print(f"{terminate_frame}")
            logger.info('Maximum number of frames reached!')
        print(f"{terminate_frame}")
        terminate_frame = terminate_frame + 1


def frame_loader(scene_info: Dict[str, List[str]], frame_number: int):
    """Function to load the scene and frame from a dataset,

    Args:
        scene_info ([type]): [description]
        frame_number (int): [description]

    Returns:
        [type]: [description]
    """
    # -- Open the rgb image.
    rgb_path = scene_info["list_color_images"][frame_number]
    rgb_image = pilimage_rgb_to_bgr(Image.open(rgb_path))

    # -- Open the depth image.
    depth_path = scene_info["list_depth_images"][frame_number]
    # Check if the depth map is in .png or .npy format
    if depth_path.endswith('.png'):
    # If depth map is in .png format (old format)
        depth_np = cv.imread(depth_path, cv.IMREAD_ANYDEPTH).astype(np.float32) / 1000
    else:
    # If depth map is in .npy format (new format)
        depth_np = np.load(depth_path).astype(np.float32) / 1000
    # depth_np = cv.imread(depth_path, cv.IMREAD_ANYDEPTH).astype(np.float32) / 1000
    # depth_np = np.load(depth_path).astype(np.float32) / 1000
    
    # -- Open the mask image.
    mask_path = scene_info["list_mask_images"][frame_number]
    mask_np = cv.imread(mask_path, cv.IMREAD_ANYDEPTH).astype(np.float32)

    # -- Get the camera matrices.
    k_depth: np.ndarray = scene_info["intrinsics"][:3, :3]  # type: ignore

    # -- Transform into tensors.
    k_depth = kornia.utils.image_to_tensor(k_depth, keepdim=False).squeeze(1)  # Bx3x3

    h_d, w_d = depth_np.shape

    return (
        rgb_image,
        depth_np,
        mask_np,
        k_depth,
        h_d,
        w_d,
    )
    
    
    
    
    
def save_point_maps(pcd, save_path_npy, save_path_png, width, height, frame_number, c_pose_w):
    """
    Save point maps in dense 2D format as .npy and .png files.

    Args:
        pcd: Open3D PointCloud object
        save_path_npy: Folder path to save .npy files
        save_path_png: Folder path to save .png files
        width: Width of the dense point map (image width)
        height: Height of the dense point map (image height)
    """
    # Ensure output directories exist
    os.makedirs(save_path_npy, exist_ok=True)
    os.makedirs(save_path_png, exist_ok=True)
    
    # Get point cloud coordinates
    points = np.asarray(pcd.points)  # Shape: (N, 3) where N = number of points
    if len(points) == 0:
        print("PointCloud is empty; no data to save.")
        return
        
    # Create a copy of points
    points_cpy = points
    ones = np.ones((points_cpy.shape[0], 1))
    points_world_h = np.hstack((points_cpy, ones))  # Homogeneous coordinates (N, 4)
    
    # Transform points from world to camera frame
    c_pose_w_inv = np.linalg.inv(c_pose_w)  # Inverse pose
    points_camera_h = (c_pose_w_inv @ points_world_h.T).T  # (N, 4)
    points_camera = points_camera_h[:, :3]  # Drop the homogeneous dimension
    
    # Initialize dense point maps with NaN (or zeros if preferred)
    dense_map = np.full((height, width, 3), np.nan, dtype=np.float32)

    # Map points to the dense point map
    # Assuming the point cloud is aligned with the depth map, use depth map indices
    for i in np.arange(0,len(points)):
        x, y, z = points[i]
        x_calc, y_calc, z_calc = points_camera[i]
        # Map the 3D point to pixel coordinates
        # Here you need mapping logic, e.g., u, v indices from intrinsic matrix
        # Placeholder example (replace with actual mapping from intrinsic and extrinsic parameters):
        u = int((x_calc / z_calc) * 255.3014678955078 + 150.208288)  # Example mapping using intrinsic parameters
        v = int((y_calc / z_calc) * 255.3014678955078 + 150.735811)

        if 0 <= u < width and 0 <= v < height:
            dense_map[v, u, 0] = x
            dense_map[v, u, 1] = y
            dense_map[v, u, 2] = z

    # Save dense map as .npy
    npy_file = os.path.join(save_path_npy, f"{frame_number}.npy")
    np.save(npy_file, dense_map)

    # Save dense map as .png (normalize values to [0, 255] for visualization)
    normalized_map = (dense_map - np.nanmin(dense_map)) / (np.nanmax(dense_map) - np.nanmin(dense_map)) * 255
    normalized_map = np.nan_to_num(normalized_map, nan=0).astype(np.uint8)
    
    # Save each channel as a separate grayscale image for simpler visualization
    for i, channel in enumerate(['x', 'y', 'z']):
        png_file = os.path.join(save_path_png, f"{frame_number}_{channel}.png")
        Image.fromarray(normalized_map[:, :, i]).save(png_file)

    print(f"Dense point map saved: \n - NPY: {npy_file} \n - PNGs: {save_path_png}")   
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    


def help_functions():
    helper = {}
    helper["a"] = "Autoplay"
    helper["s"] = "Stop Autoplay"
    helper["n"] = "Next Image"
    helper["j"] = "Next Image x10"
    helper["p"] = "Previous Image"
    helper["\x08"] = "(Backslash) Previous Scene"
    helper[" "] = "(Space bar) Next Scene"
    helper["h"] = "Print help"
    helper["q"] = "Quit program"
    return helper


def print_help():
    logger.info("Printing help:")
    for k, v in help_functions().items():
        print(k, ":\t", v)

        
def ema_update(current_pose, previous_pose_1, previous_pose_0, ema_scale, alpha=0.5, beta=0.35, gamma=0.15, frame_num=1):

    # Calculate the scaling factor based on the number of frames
    scaling_factor = 1 - math.exp(-frame_num * ema_scale)
    """Applies Exponential Moving Average (EMA) smoothing to the camera pose."""
    return (alpha * current_pose + beta * previous_pose_1 + gamma * previous_pose_0) * scaling_factor + current_pose * (1 - scaling_factor)    
    

def write_cameras_txt(file_path: str, width: int, height: int, fx: float, fy: float, cx: float, cy: float):
    """Write camera intrinsics to COLMAP's cameras.txt format for the PINHOLE model."""
    with open(file_path, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write("# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")


def write_images_txt(file_path: str, poses: List[np.ndarray], image_names: List[str], camera_id: int = 1):
    """Write camera poses, image names, and keypoints to COLMAP's images.txt format."""
    from scipy.spatial.transform import Rotation as R

    with open(file_path, "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")

        for i, pose in enumerate(poses):
            rotation_matrix = pose[:3, :3]
            translation_vector = pose[:3, 3]
            
            if False:                                                            # True if the camera poses are required to be inverted
                # Construct original pose matrix
                invert_pose = np.eye(4)
                invert_pose[:3, :3] = rotation_matrix
                invert_pose[:3, 3] = translation_vector
                invert_pose = np.linalg.inv(invert_pose)
            
                rotation_matrix = invert_pose[:3, :3]
                translation_vector = invert_pose[:3, 3]
            
            quaternion = R.from_matrix(rotation_matrix).as_quat()  # [qx, qy, qz, qw]

            # First line: Image pose
            f.write(
                f"{i+1} {quaternion[3]} {quaternion[0]} {quaternion[1]} {quaternion[2]} "
                f"{translation_vector[0]} {translation_vector[1]} {translation_vector[2]} {camera_id} {image_names[i]}\n"
            )

            # Second line: Placeholder for keypoints and 3D point IDs
            f.write("0 0 -1\n")  # Add more realistic data if available



def write_points3D_txt(file_path: str, points: np.ndarray, colors: np.ndarray = None):
    """Append 3D points to COLMAP's points3D.txt format."""
    # Determine the starting POINT3D_ID
    if not os.path.exists(file_path):
        # If the file doesn't exist, create it and write the header
        with open(file_path, "w") as f:
            f.write("# 3D point list with one line of data per point:\n")
            f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        starting_id = 1
    else:
        # If the file exists, determine the last POINT3D_ID
        with open(file_path, "r") as f:
            lines = f.readlines()
            # Find the last non-header line to get the last POINT3D_ID
            data_lines = [line for line in lines if not line.startswith("#")]
            starting_id = len(data_lines) + 1

    # Append points to the file
    with open(file_path, "a") as f:
        for i, point in enumerate(points):
            if colors is not None:
                color = colors[i]
                r, g, b = (int(color[0] * 255), int(color[1] * 255), int(color[2] * 255))
            else:
                r, g, b = 255, 255, 255  # Default to white if no color

            error = 0.0  # Placeholder for reprojection error
            track = ""  # Placeholder for track data
            f.write(f"{starting_id + i} {point[0]} {point[1]} {point[2]} {r} {g} {b} {error} {track}\n")
            

def project_points_to_pixels(points3D, k_intrinsic, width, height):
    pixel_locations = []
    for point in points3D:
        x, y, z = point
        if z > 0:  # Avoid projecting points behind the camera
            u = int((x / z) * k_intrinsic[0, 0] + k_intrinsic[0, 2])
            v = int((y / z) * k_intrinsic[1, 1] + k_intrinsic[1, 2])
            if 0 <= u < width and 0 <= v < height:
                pixel_locations.append((u, v))
            else:
                pixel_locations.append((-1, -1))  # Invalid location
        else:
            pixel_locations.append((-1, -1))  # Invalid location for points behind the camera
    return pixel_locations
    

def write_featmap_to_txt(featmap, file_path):
    """
    Writes the contents of the featmap to a text file for review.

    Args:
        featmap (list): List of features with each feature represented as a tuple.
        file_path (str): Path to the text file where the featmap will be saved.
    """
    try:
        with open(file_path, 'w') as f:
            # Write header
            f.write("# featmap data: (x, y, z, r, g, b, frame_number, pixel_x, pixel_y, ...)\n")
            f.write("# Each line represents a feature point and its properties\n")

            # Write each feature in featmap
            for feature in featmap:
                f.write(", ".join(map(str, feature)) + "\n")

        print(f"featmap data successfully written to {file_path}")
    except Exception as e:
        print(f"Error writing featmap to file: {e}")




















def normalize_to_unit_sphere(points):
    """Normalize points to fit inside a unit sphere."""
    centroid = np.mean(points, axis=0)
    points -= centroid  # Center the points
    max_distance = np.max(np.linalg.norm(points, axis=1))
    points /= max_distance  # Scale to unit sphere
    return points, centroid, max_distance
    
def sample_points_on_unit_sphere(num_points, seed=42, random=False):
    """Sample random points on the unit sphere with a fixed seed for reproducibility."""
    
    if random == True:
        np.random.seed(seed)  # Set the seed for reproducibility
        phi = np.random.uniform(0, 2 * np.pi, num_points)
        costheta = np.random.uniform(-1, 1, num_points)
        theta = np.arccos(costheta)
    else:
        phi = np.linspace(0, 2 * np.pi, num_points)
        costheta = np.linspace(-1, 1, num_points)
        theta = np.arccos(costheta)

    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return np.stack([x, y, z], axis=1)
    
def find_closest_points_subset(points3D, random_points, subset_size, return_indices=False):
    """Find closest points from a random subset of points3D for each random point."""
    sampled_indices = np.random.choice(points3D.shape[0], subset_size, replace=False)
    sampled_subset = points3D[sampled_indices]
    tree = cKDTree(sampled_subset)

    closest_points = []
    closest_indices = []
    for random_point in random_points:
        _, index = tree.query(random_point)  # Find nearest neighbor in subset
        closest_points.append(sampled_subset[index])
        closest_indices.append(sampled_indices[index])

    if return_indices:
        return np.array(closest_points), closest_indices
    return np.array(closest_points)
    
def rescale_points(points, centroid, scale_factor):
    """Rescale points from normalized space back to original scale."""
    points *= scale_factor * 1000
    points += centroid
    return points
    
def deduplicate_points(points, colors=None):
    """Remove duplicate points."""
    unique_points, indices = np.unique(points, axis=0, return_index=True)
    unique_colors = colors[indices] if colors is not None else None
    return unique_points, unique_colors

# Main function
def sample_points_from_pointcloud(points3D, colors3D, num_samples, subset_size):
    # Normalize points
    # normalized_points, centroid, scale_factor = normalize_to_unit_sphere(points3D)

    # Generate random points on unit sphere
    # random_points = sample_points_on_unit_sphere(num_samples)

    # Find closest points and their indices in subsets of points3D
    # sampled_points, sampled_indices = find_closest_points_subset(
    #     normalized_points, random_points, subset_size, return_indices=True
    # )

    # Rescale sampled points to original scale
    # rescaled_points = rescale_points(sampled_points, centroid, scale_factor)

    # Sample colors using the indices
    # sampled_colors = colors3D[sampled_indices] if colors3D is not None else None
    
    # rescaled_points, sampled_colors = deduplicate_points(rescaled_points, sampled_colors)
    
    # subset_size = 250
    sampled_indices = np.random.choice(points3D.shape[0], subset_size, replace=False)
    rescaled_points = points3D[sampled_indices]
    sampled_colors  = colors3D[sampled_indices] if colors3D is not None else None

    return rescaled_points, sampled_colors, sampled_indices

            
            
if __name__ == "__main__":
    main()
