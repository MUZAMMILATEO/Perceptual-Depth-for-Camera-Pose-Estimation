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
from collections import defaultdict
import torch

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

def tic(cuda_sync=False):
    if cuda_sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()

def toc(t0, cuda_sync=False):
    if cuda_sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time() - t0
    
def reset_peak_vram():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

def peak_vram_gb():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_reserved(0) / (1024**3)
    return 0.0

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
    vis_3d.create_window("MK-Net-3D", 1920 // 2, 1080 // 2, visible=False)
    vis_depth.create_window("Depth", 256, 192, visible=False)
    estimated_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.0075)
    estimated_pose = np.eye(4)
    smoothed_pose_0 = np.eye(4)
    smoothed_pose_1 = np.eye(4)
    ema_scale = args.ema_scaling_factor
    automode = False

    pe = RTDL()

    keyframe_image = []
    keyframe_depth_image = []
    poses_register = dict()
    poses_register["scene_info"] = []
    poses_register["frame_number"] = []
    poses_register["estimated_pose"] = []
    folder_to_save_results = Path(args.folder_output)
    if not (folder_to_save_results.exists()):
        folder_to_save_results.mkdir(parents=True, exist_ok=True)
    output_path = folder_to_save_results / (time.strftime("%Y%m%d-%H%M%S") + ".pkl")
    scales = args.scales_tracking
    
    # --- profiling accumulators ---
    prof_counts = defaultdict(int)
    prof_sums   = defaultdict(float)
    vram_sums   = defaultdict(float)
    # keys used: 'load','build','pose','vis','total'

    while not done:
        t_total0 = tic()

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
            vis_3d.update_geometry(estimated_frame)

        # Get current camera
        ctr = vis_3d.get_view_control()
        cam = ctr.convert_to_pinhole_camera_parameters()

        # -- Open pose
        estimated_frame.transform(np.linalg.inv(estimated_pose))

        # -- Open data
        t0 = tic()
        (
            rgb_image_registered,
            depth_np,
            mask_np,
            k_depth,
            h_d,
            w_d,
        ) = frame_loader(scene_info, frame_number)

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
        t_load = toc(t0)

        # Scale factor for depth maps
        t0 = tic()
        reset_peak_vram()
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
        t_build = toc(t0)
        vram_build = peak_vram_gb()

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
                t0 = tic()
                reset_peak_vram()
                pe.run(new_frame_, frame_number, rgb_image_registered, True)  
                t_pose = toc(t0) 
                vram_pose = peak_vram_gb()  
            else:
                t_pose = 0.0                             # Als dit niet het eerste sleutelframe is, voer dan een pose-schatting
                vram_pose = 0.0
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
            
            # Rotate the point cloud 180 degrees around the x-axis to flip it upside down
            rotation_matrix = np.eye(4)
            rotation_matrix[1, 1] = -1
            rotation_matrix[2, 2] = -1
            pcd.transform(rotation_matrix)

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

            vis_3d.update_geometry(pcd)

        else:
            t0 = tic()
            reset_peak_vram()
            pe.run(new_frame, frame_number, rgb_image_registered, True)
            t_pose = toc(t0)
            vram_pose = peak_vram_gb()
            
            # Scale down the translation component of the camera pose
            translation = new_frame.c_pose_w[:3, 3]
            scale_factor =  1.0  # Adjust as needed
            scaled_translation = translation * scale_factor
            new_frame.c_pose_w[:3, 3] = scaled_translation
            scaled_rotation = cv.Rodrigues(cv.Rodrigues(new_frame.c_pose_w[:3, :3])[0] * scale_factor)[0]
            new_frame.c_pose_w[:3, :3] = scaled_rotation
            
            ref_kf = pe.reference_keyframe

        t0 = tic()
        reset_peak_vram()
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
            points.append(new_point)
            line_mesh = LineMesh(points, radius=0.0005)
            line_mesh_geoms = line_mesh.cylinder_segments
            vis_3d.update_geometry(*line_mesh_geoms)
            del points[0]

        logger.info(
            f"frame {frame_number:d}"
        )
        logger.info(f"")
        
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

        a_file = open(str(output_path), "wb")
        pickle.dump(poses_register, a_file)
        a_file.close()

        camera_ = o3d.camera.PinholeCameraParameters()
        camera_.intrinsic = cam.intrinsic
        camera_.extrinsic = cam.extrinsic
        # ctr.convert_from_pinhole_camera_parameters(camera_)
        cv.imshow("CAMERA WINDOW", pilimage_to_numpy_array(frame))
        t_vis = toc(t0)
        vram_vis = peak_vram_gb()
        
        t_total = toc(t_total0)

        # accumulate
        prof_counts['load']  += 1; prof_sums['load']  += t_load
        prof_counts['build'] += 1; prof_sums['build'] += t_build
        prof_counts['pose']  += 1; prof_sums['pose']  += t_pose
        prof_counts['vis']   += 1; prof_sums['vis']   += t_vis
        prof_counts['total'] += 1; prof_sums['total'] += t_total

        # ADD: accumulate VRAM
        vram_sums['build'] += vram_build
        vram_sums['pose']  += vram_pose
        vram_sums['vis']   += vram_vis

        print(
            f"[PROFILE] load={t_load*1000:.1f} ms | build={t_build*1000:.1f} ms (VRAM {vram_build:.2f} GB) | "
            f"pose={t_pose*1000:.1f} ms (VRAM {vram_pose:.2f} GB) | "
            f"vis={t_vis*1000:.1f} ms (VRAM {vram_vis:.2f} GB) | "
            f"total={t_total*1000:.1f} ms"
        )

        while cv.getWindowProperty("CAMERA WINDOW", 0) >= 0:

            # vis_3d.poll_events()
            # vis_3d.update_renderer()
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

    # --- summary ---
    if prof_counts['total'] > 0:
        n = prof_counts['total']
        avg = {k: (prof_sums[k] / prof_counts[k]) for k in prof_counts}
        fps = 1.0 / avg['total'] if avg['total'] > 0 else 0.0
        avg_vram_build = vram_sums['build'] / prof_counts['build'] if prof_counts['build'] else 0.0
        avg_vram_pose  = vram_sums['pose']  / prof_counts['pose']  if prof_counts['pose']  else 0.0
        avg_vram_vis   = vram_sums['vis']   / prof_counts['vis']   if prof_counts['vis']   else 0.0

        print("\n========== PIPELINE PROFILE (avg over frames) ==========")
        print(f"Load:  {avg['load']*1000:.1f} ms")
        print(f"Build: {avg['build']*1000:.1f} ms | peak VRAM: {avg_vram_build:.2f} GB")
        print(f"Pose:  {avg['pose']*1000:.1f} ms | peak VRAM: {avg_vram_pose:.2f} GB")
        print(f"Vis:   {avg['vis']*1000:.1f} ms | peak VRAM: {avg_vram_vis:.2f} GB")
        print(f"Total: {avg['total']*1000:.1f} ms  |  FPS: {fps:.2f}")
        print("========================================================\n")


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


if __name__ == "__main__":
    main()
