import time
import numpy
import os

from logzero import logger
from pytorch3d.transforms.so3 import so3_exponential_map
import torch
import torch.autograd

from pytorch3d.transforms.so3 import so3_exponential_map
import cv2 as cv
from tools.optimization.frame import create_frame

from tools.optimization.error_functions.pose_odometry import (
    error_pose_optimization,
    error_pose_optimization_jac,
)
from tools.optimization.error_functions.rotation_odometry import (
    error_pose_rotation_jac,
    error_rotation_optimization,
)
from tools.optimization.frame import Frame
from tools.optimization.optimization_algorithms_DL import dogleg
# from tools.optimization.optimization_algorithms_LM import levenberg_marquardt


def perturb_pose_matrix(pose_matrix, perturbation_scale = 0.01):
    """
    Perturbs the translation component of a 4x4 pose matrix while ensuring the resulting matrix remains non-singular.

    Args:
        pose_matrix (np.ndarray): The original 4x4 pose matrix (shape: (4, 4)).
        perturbation_scale (float): The standard deviation for the perturbation noise. Default is 0.01.

    Returns:
        np.ndarray: The perturbed non-singular 4x4 pose matrix.
    """
    # Check if the input is a valid 4x4 matrix
    assert pose_matrix.shape == (4, 4), "Input must be a 4x4 matrix."

    # Extract the translation component (last column, first 3 elements)
    translation = pose_matrix[:3, 3]

    # Perturb the translation component
    perturbed_translation = translation + numpy.random.normal(scale=perturbation_scale, size=translation.shape)

    # Check if the perturbed translation leads to a degenerate translation
    if numpy.linalg.norm(perturbed_translation) < 1e-8:
        # Prevent translation from becoming too small, which could lead to degeneracy
        perturbed_translation = translation + numpy.array([1e-3, 1e-3, 1e-3])

    # Create a new 4x4 pose matrix with the perturbed translation
    perturbed_pose_matrix = pose_matrix.copy()
    perturbed_pose_matrix[:3, 3] = perturbed_translation
    
    if numpy.linalg.det(perturbed_pose_matrix) < 1e-8:
        error("Singular matrix!")
    else:
        print(f"Determinant of perturbed matrix: {numpy.linalg.det(perturbed_pose_matrix)}")

    return perturbed_pose_matrix



class RTDL:
    """
    Class to perform pose estimation given a reference keyframe
    """

    def __init__(self, preoptimize_rotation: bool = True) -> None:
        """
        Constructor for the pose estimation
        """
        self.preoptimize_rotation = preoptimize_rotation

    def set_ref_keyframe(self, Keyframe: Frame) -> None:
        """Set a reference keyframe to track

        Args:
            Keyframe (Frame): Keyframe with depth to track.
        """
        self.reference_keyframe = Keyframe

    def frames_to_numpy_array(self, frame_to_track: Frame) -> torch.Tensor:
        """
        Create a paramater array for the SE(3) optimization

        Returns:
            np.array: parameter array
        """
        # All the elements initializated as zero
        return torch.zeros((6,)).to(frame_to_track.device)

    def frames_to_numpy_array_rot(self, frame_to_track: Frame) -> torch.Tensor:
        """
        Create a paramater array for the rotation optimization

        Returns:
            np.array: parameter array
        """
        # All the elements initializated as zero
        return torch.zeros((3,)).to(frame_to_track.device)

    def update_frames(self, x: torch.Tensor, frame_to_track: Frame) -> None:
        """
        Updating frames after the optimization

        Args:
            frames_to_process (List[Frame]): [description]

        Returns:
            np.array: [description]
        """
        # Updating pose
        
        temp_mat = self.reference_keyframe.c_pose_w - frame_to_track.c_pose_w_tc.detach().cpu().numpy()
        temp_mat = temp_mat**2
        temp_mat = numpy.sum(temp_mat)
        temp_mat = numpy.sqrt(temp_mat)
        print(f"TEMP_MAT::: \n{temp_mat}")
        
        # ------------------------------------------------------------------------------
        
        if True or temp_mat < 0.09999999:
        
            Rupd_ = so3_exponential_map(x[0:3].unsqueeze(0)).double()
            tupd_ = x[3:6]
            frame_to_track.c_pose_w_tc[0:3, 0:3] = (
                Rupd_ @ frame_to_track.c_pose_w_tc[0:3, 0:3]
            )
            frame_to_track.c_pose_w_tc[0:3, 3] = (
                Rupd_ @ frame_to_track.c_pose_w_tc[0:3, 3] + tupd_
            )
        
            frame_to_track.c_pose_w = frame_to_track.c_pose_w_tc.detach().cpu().numpy()

    def update_frames_rot(self, x: torch.Tensor, frame_to_track: Frame) -> None:
        """
        Updating frames after the optimization

        Args:
            frames_to_process (List[Frame]): [description]

        Returns:
            np.array: [description]
        """
        idx = 0

        # Updating pose
        
        temp_mat = self.reference_keyframe.c_pose_w - frame_to_track.c_pose_w_tc.detach().cpu().numpy()
        temp_mat = temp_mat**2
        temp_mat = numpy.sum(temp_mat)
        temp_mat = numpy.sqrt(temp_mat)
        print(f"TEMP_MAT::: \n{temp_mat}")
        
        # ------------------------------------------------------------------------------
        
        if True or temp_mat < 0.09999999:
        
            Rupd_ = so3_exponential_map(x[idx : idx + 3].unsqueeze(0)).double()
            frame_to_track.c_pose_w_tc[0:3, 0:3] = (
                Rupd_ @ frame_to_track.c_pose_w_tc[0:3, 0:3]
            )
            frame_to_track.c_pose_w_tc[0:3, 3] = Rupd_ @ frame_to_track.c_pose_w_tc[0:3, 3]
            frame_to_track.c_pose_w = frame_to_track.c_pose_w_tc.detach().cpu().numpy()
            
    def compute_jacobian(self, frame_to_track: Frame, scale: int) -> torch.Tensor:
        """
        Compute the Jacobian matrix of the photometric error with respect to the pose parameters.

        Parameters:
            frame_to_track: The current frame being tracked.
            scale: The current scale level in the pyramid.

        Returns:
            J: The Jacobian matrix.
        """
        num_residuals = frame_to_track.pyr_gray_tc[scale].numel()
        J = torch.zeros((num_residuals, 6), dtype=torch.float32, device=frame_to_track.device)

        perturbation = 1e-4  # Small perturbation for finite differences

        for i in range(6):
            delta = torch.zeros(6, dtype=torch.float32, device=frame_to_track.device)
            delta[i] = perturbation  # Perturb each pose parameter

            # Apply perturbation to pose
            if i < 3:  # First three parameters correspond to rotation
                Rupd = so3_exponential_map(delta[0:3].unsqueeze(0)).squeeze(0).double()
                perturbed_pose = torch.eye(4, dtype=torch.double, device=frame_to_track.device)
                perturbed_pose[0:3, 0:3] = torch.mm(Rupd, frame_to_track.c_pose_w_tc[0:3, 0:3])
                perturbed_pose[0:3, 3] = frame_to_track.c_pose_w_tc[0:3, 3]
            else:  # Last three parameters correspond to translation
                perturbed_pose = frame_to_track.c_pose_w_tc.clone()
                perturbed_pose[0:3, 3] += delta[3:6]

            perturbed_frame = create_frame(
                c_pose_w=perturbed_pose.cpu().numpy(),
                c_pose_w_gt=None,
                gray_image=frame_to_track.pyr_gray[scale],
                mask_image=frame_to_track.mask,  # Use the existing mask
                rgbimage=frame_to_track.rgbimage,
                depth=frame_to_track.depth.cpu().numpy() if frame_to_track.depth is not None else None,
                k=frame_to_track.pyr_k[scale],
                idx=frame_to_track.idx,
                ref_camera=frame_to_track.ref_camera,
                scales=frame_to_track.number_of_pyr,
                code_size=frame_to_track.code.size(1),
                device_name=frame_to_track.device.type,
            )

            # Calculate the photometric error with the perturbed pose
            error = error_pose_optimization(
                delta, perturbed_frame, self.reference_keyframe, scale=scale, plot=False
            )
            
            print(f"The shape of error is {error.shape} and that of the perturbation is {numpy.shape(perturbation)}")

            # Compute the Jacobian column as the derivative of the error with respect to the perturbation
            J[:, i] = error.flatten() / perturbation

        return J
        
    def compute_pose_covariance(self, J: torch.Tensor) -> torch.Tensor:
        """
        Compute the pose covariance matrix from the Jacobian.

        Parameters:
            J: The Jacobian matrix.

        Returns:
            Sigma_xi: The pose covariance matrix of size (6, 6).
        """
        I = J.T @ J  # Information matrix
        Sigma_xi = torch.inverse(I + 1e-6 * torch.eye(6, device=J.device))  # Regularization for numerical stability
        return Sigma_xi

    def propagate_uncertainty(self, J: torch.Tensor, Sigma_xi: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
        """
        Propagate the pose covariance matrix to obtain an uncertainty map in the image space using batch processing.

        Parameters:
            J: The Jacobian matrix.
            Sigma_xi: The pose covariance matrix.
            batch_size: The number of rows to process at a time.

        Returns:
            Sigma_pixel: The propagated uncertainty in the image space.
        """
        num_pixels = J.size(0)
        Sigma_pixel = torch.zeros((num_pixels), device=J.device)

        for i in range(0, num_pixels, batch_size):
            end_i = min(i + batch_size, num_pixels)
            J_batch = J[i:end_i, :]
            Sigma_pixel[i:end_i] = torch.diag(J_batch @ Sigma_xi @ J_batch.T)

        return Sigma_pixel

    def generate_uncertainty_map(self, Sigma_pixel: torch.Tensor) -> torch.Tensor:
        """
        Generate the uncertainty map by extracting the variance for each pixel.

        Parameters:
            Sigma_pixel: The propagated uncertainty matrix.

        Returns:
            uncertainty_map: The uncertainty map indicating the variance at each pixel.
        """
        uncertainty_map = Sigma_pixel
        return uncertainty_map
        
    def save_uncertainty_map(self, uncertainty_map: torch.Tensor, frame_index: int, rgb_image_registered, output_dir: str, overlaid_dir: str, mask_dir: str) -> None:
        """
        Save the uncertainty map as an image file with the frame index as the filename.

        Parameters:
            uncertainty_map: The uncertainty map tensor.
            frame_index: The index of the frame being processed.
            output_dir: The directory where the uncertainty maps will be saved.
        """
        
        width, height = rgb_image_registered.size
        
        # Ensure the output directory exists
        os.makedirs(output_dir, exist_ok=True)

        # Reshape the uncertainty map to the size of the RGB image
        uncertainty_map_np = uncertainty_map.cpu().numpy().reshape((height, width))

        # Normalize the uncertainty map to [0, 255] for visualization purposes
        uncertainty_map_normalized = cv.normalize(uncertainty_map_np, None, 0, 255, cv.NORM_MINMAX)

        # Convert to 8-bit unsigned integer type
        uncertainty_map_normalized = uncertainty_map_normalized.astype(numpy.uint8)
        
        # Apply the Viridis colormap
        uncertainty_map_colored = cv.applyColorMap(uncertainty_map_normalized, cv.COLORMAP_VIRIDIS)
        
        # Convert the rgb_image_registered to a NumPy array if it's not already one
        if not isinstance(rgb_image_registered, numpy.ndarray):
            try:
                # If it's a tensor, convert it to a NumPy array
                if isinstance(rgb_image_registered, torch.Tensor):
                    rgb_image_registered = rgb_image_registered.cpu().numpy()
                else:
                    # Try converting from other formats (e.g., PIL Image)
                    rgb_image_registered = numpy.array(rgb_image_registered)
            except Exception as e:
                raise TypeError(f"Could not convert rgb_image_registered to a NumPy array: {e}")
        
        # Resize the RGB image if it doesn't match the dimensions of the uncertainty map
        rgb_image_resized = cv.resize(rgb_image_registered, (width, height))

        # Overlay the uncertainty map on top of the RGB image
        # overlay = cv.addWeighted(rgb_image_resized, 0.6, uncertainty_map_colored, 0.4, 0)
        
        # Replace pixels in the RGB image where the uncertainty map value is greater than 20
        mask = uncertainty_map_normalized > 3 # 10
        rgb_image_resized[mask] = uncertainty_map_colored[mask]
        
        # Save the map overlaid rgb image with the frame index as the filename
        overlaid_map_filename = os.path.join(overlaid_dir, f"{frame_index:010d}.png")
        cv.imwrite(overlaid_map_filename, rgb_image_resized)

        # Save the uncertainty map with the frame index as the filename
        uncertainty_map_filename = os.path.join(output_dir, f"{frame_index:010d}.png")
        cv.imwrite(uncertainty_map_filename, uncertainty_map_colored)
        logger.info(f"Saved uncertainty map to {uncertainty_map_filename}")
        
        # Compute the binary mask by thresholding the uncertainty map
        threshold_value = numpy.max(uncertainty_map_np) * 0.01
        binary_mask = (uncertainty_map_np >= threshold_value).astype(numpy.uint8) * 255  # Convert to binary mask
        
         # Save the binary mask with the frame index as the filename
        binary_mask_filename = os.path.join(mask_dir, f"{frame_index:010d}.png")
        cv.imwrite(binary_mask_filename, binary_mask)
        logger.info(f"Saved binary mask to {binary_mask_filename}")
        
    def uncertainty_propagation(self, frame_to_track: Frame, scale: int) -> torch.Tensor:
        """
        Perform uncertainty propagation after pose optimization.

        Parameters:
            frame_to_track: The current frame being tracked.
            scale: The scale level at which to compute the Jacobian and uncertainties.

        Returns:
            uncertainty_map: The final uncertainty map.
        """
        # Compute the Jacobian matrix at the given scale
        J = self.compute_jacobian(frame_to_track, scale)
        
        # Compute the pose covariance matrix from the Jacobian
        Sigma_xi = self.compute_pose_covariance(J)
        
        # Propagate the uncertainty to the image space
        Sigma_pixel = self.propagate_uncertainty(J, Sigma_xi, 500)
        
        # Generate the uncertainty map
        uncertainty_map = self.generate_uncertainty_map(Sigma_pixel)
        
        return uncertainty_map

    def run(
        self, frame_to_track: Frame, frame_number_un: int, rgb_image_registered, verbose: bool = True, show_error: bool = False
    ) -> None:
        """
        Evaluate the photometric cost of the problem with the current state.

        Returns:
            float: photometric error accumulated
        """
        
        a = time.time()
        max_ite = 5 #150
        step = 10e-5

        for scale in range(frame_to_track.number_of_pyr - 1, -1, -1):

            if (scale == frame_to_track.number_of_pyr - 1) and (
                self.preoptimize_rotation
            ):

                def initial_frame_to_np_():
                    return {"x": self.frames_to_numpy_array_rot(frame_to_track)}

                def fun_to_optimize_(x_dict):
                    x = x_dict["x"]
                    return error_rotation_optimization(
                        x,
                        frame_to_track,
                        self.reference_keyframe,
                        scale=scale,
                        plot=False,
                    )

                def jac_func_(x_dict, error_=None):
                    x = x_dict["x"]
                    return error_pose_rotation_jac(
                        x,
                        frame_to_track,
                        self.reference_keyframe,
                        scale=scale,
                        plot=False,
                    )

                def update_frames_(x_dict):
                    x = x_dict["x"]
                    self.update_frames_rot(x, frame_to_track)

                dogleg(
                    fun_to_optimize_,
                    initial_frame_to_np_,
                    update_frames_,
                    estimate_jacobian=jac_func_,
                    max_ite=max_ite,
                    verbose=verbose,
                )

            def initial_frame_to_np():
                return {"x": self.frames_to_numpy_array(frame_to_track)}

            def fun_to_optimize(x_dict):
                x = x_dict["x"]
                return error_pose_optimization(
                    x, frame_to_track, self.reference_keyframe, scale=scale, plot=False,
                )

            def jac_func(x_dict, error_=None):
                x = x_dict["x"]
                return error_pose_optimization_jac(
                    x, frame_to_track, self.reference_keyframe, scale=scale, plot=False,
                )

            def update_frames(x_dict):
                x = x_dict["x"]
                self.update_frames(
                    x, frame_to_track,
                )

            dogleg(
                fun_to_optimize,
                initial_frame_to_np,
                update_frames,
                estimate_jacobian=jac_func,
                max_ite=max_ite,
                verbose=verbose,
            )
            
            if False: # scale == 0 and frame_to_track.idx>1:
                perturbation_err = []
                original_pose = frame_to_track.c_pose_w
                refined_poses = []
                refined_poses_tc = []
                for perturb in range(5):
                
                    perturbed_pose_mat = perturb_pose_matrix(original_pose, perturbation_scale = 0.001)
                    print(f"Original pose: {original_pose} and perturbed pose: {perturbed_pose_mat}")
                    # perturbed_pose_mat[0:3,3] = original_pose[0:3,3]
                    frame_to_track.c_pose_w = perturbed_pose_mat
                    frame_to_track.c_pose_w_tc = torch.tensor(perturbed_pose_mat, dtype=torch.double, device=frame_to_track.device)

                
                    def initial_frame_to_np():
                        return {"x": self.frames_to_numpy_array(frame_to_track)}

                    def fun_to_optimize(x_dict):
                        x = x_dict["x"]
                        return error_pose_optimization(
                            x, frame_to_track, self.reference_keyframe, scale=scale, plot=False,
                        )

                    def jac_func(x_dict, error_=None):
                        x = x_dict["x"]
                        return error_pose_optimization_jac(
                            x, frame_to_track, self.reference_keyframe, scale=scale, plot=False,
                        )

                    def update_frames(x_dict):
                        x = x_dict["x"]
                        self.update_frames(
                            x, frame_to_track,
                        )

                    perturbation_error = dogleg(
                        fun_to_optimize,
                        initial_frame_to_np,
                        update_frames,
                        estimate_jacobian=jac_func,
                        max_ite=max_ite,
                        verbose=verbose,
                    )
                    
                    refined_poses.append(frame_to_track.c_pose_w)
                    refined_poses_tc.append(frame_to_track.c_pose_w_tc)
                    perturbation_err.append(perturbation_error)
                    
                # Find the index of the minimum error
                min_error_index = numpy.argmin(perturbation_err)
    
                # Retrieve the perturbed pose with the minimum error
                frame_to_track.c_pose_w = refined_poses[min_error_index]
                frame_to_track.c_pose_w_tc = refined_poses_tc[min_error_index]
                best_error = perturbation_err[min_error_index]
                    
                    
                
                print(f"perturbation_err for frame {frame_to_track.idx} : {perturbation_err}")
                
            
            if scale==0:
                # uncertainty_map = self.uncertainty_propagation(frame_to_track, scale)                   # uncomment this line to compute uncertainty map
                
                output_path   = "/home/khanm/workfolder/Muzammil_SLAM/output/track1/uncertain/"
                overlaid_path = "/home/khanm/workfolder/Muzammil_SLAM/output/track1/uncertain_overlay/"
                mask_dir      = "/home/khanm/workfolder/Muzammil_SLAM/output/track1/mask_new/"
            
                # Save the uncertainty map to the specified output directory using the frame index
                # self.save_uncertainty_map(uncertainty_map, frame_number_un, rgb_image_registered, output_path, overlaid_path, mask_dir)      # uncomment this line to save uncertainty map

        b = time.time()

        logger.info(str((b - a) * 1000) + " ms for pose estimation")
        print(f"REFERENCE FRAME POSITION: {self.reference_keyframe.c_pose_w} \nCURRENT FRAME POSITION: {frame_to_track.c_pose_w}")