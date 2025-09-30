import kornia
import numpy as np
import torch

from tools.geometry.depth_to_flow import _backproject_points, _transform_points
from .utils import _plot_real_synth_error

# def huber_loss(error, delta=1.0):
#     """
#     Compute the Huber loss for the given error.
#     
#     Parameters:
#     error (torch.Tensor): The error tensor between two images or poses.
#    delta (float): The threshold for switching between quadratic and linear behavior.
# 
#     Returns:
#     torch.Tensor: The computed Huber loss.
#     """
#     abs_error = torch.abs(error)
#     quadratic = torch.where(abs_error <= delta, 0.5 * error ** 2, delta * (abs_error - 0.5 * delta))
#     return quadratic

# def tukey_loss(error, c=1.0):
#     """
#     Compute the Tukey's Biweight loss for the given error.
#     
#     Parameters:
#     error (torch.Tensor): The error tensor between two images or poses.
#     c (float): The threshold parameter for Tukey's Biweight loss.
# 
#     Returns:
#     torch.Tensor: The computed Tukey loss.
#     """
#     abs_error = torch.abs(error)
#     loss = torch.where(
#         abs_error <= c,
#         (c**2 / 6) * (1 - (1 - (error / c)**2)**3),
#         torch.tensor(c**2 / 6, device=error.device)
#     )
#     return loss
    
# def charbonnier_loss(error, epsilon=1e-3):
#     """
#     Compute the Charbonnier loss for the given error.
#     
#     Parameters:
#     error (torch.Tensor): The error tensor between two images or poses.
#     epsilon (float): Small constant for numerical stability.
# 
#     Returns:
#     torch.Tensor: The computed Charbonnier loss.
#     """
#     loss = torch.sqrt(error ** 2 + epsilon ** 2)
#     print(f"Max Charbonnier Loss: {torch.max(loss)}")
#     return loss


def photometric_error_gen(
    i_pose_w: torch.Tensor,
    depth_ref: torch.Tensor,
    depth_track: torch.Tensor,
    k_ref: torch.Tensor,
    j_pose_w: torch.Tensor,
    k_j_target: torch.Tensor,
    color_i: torch.Tensor,
    color_j: torch.Tensor,
    gray_i: torch.Tensor,
    gray_j: torch.Tensor,
    margins: int = 12,
    saturation: int = 254,
    plot: bool = False,
) -> np.array:
    """
    Estimate the photometric error of the back-projection of the
    first frame observed in a second frame.


    Args:
        i_pose_w: torch.tensor, # [B_refx4x4]
        depth_ref: torch.tensor, # [B_refx1xHxW]
        K_ref: torch.tensor, # [1x3x3]
        j_pose_w: torch.tensor, # [Bx4x4]
        k_target: torch.tensor, # [Bx3x3]
        gray_ref: torch.tensor, # [B_refxHxW]
        gray_target: torch.tensor, # [BxHxW]
        plot: bool, plot image. Just for debugging.
    Returns:
        error_ij # [BxHxW]
    """
    """
    Estimate the photometric error of the back-projection of the
    first frame observed in a second frame.


    Args:
        i_pose_w: torch.tensor, # [B_refx4x4]
        depth_ref: torch.tensor, # [B_refx1xHxW]
        K_ref: torch.tensor, # [1x3x3]
        j_pose_w: torch.tensor, # [Bx4x4]
        k_target: torch.tensor, # [Bx3x3]
        gray_ref: torch.tensor, # [B_refxHxW]
        gray_target: torch.tensor, # [BxHxW]
        plot: bool, plot image. Just for debugging.
    Returns:
        error_ij # [BxHxW]
    """
    i_points_3d_i = _backproject_points(
        depth_ref, k_ref, normalize_points=False,
    )  # NxHxWx3

    i_points_3d_j = _transform_points(
        i_points_3d_i.float(), i_pose_w.float(), j_pose_w.float(),
    )  # NxHxWx3

    i_points_2d_j: torch.Tensor = i_points_3d_j.new_zeros(
        (i_points_3d_j.shape[0], i_points_3d_j.shape[1], i_points_3d_j.shape[2], 2)
    )
    for j in range(0, i_points_3d_j.shape[0]):
        i_points_2d_j[j, ...] = kornia.geometry.project_points(
            i_points_3d_j[j, ...], k_j_target[j, ...]
        )

    height, width = gray_j.shape[-2:]
    i_points_2d_j_norm: torch.Tensor = kornia.geometry.normalize_pixel_coordinates(
        i_points_2d_j, height, width
    ).double()

    image_j_in_i_0 = torch.nn.functional.grid_sample(
        color_j[..., 0].double(), i_points_2d_j_norm, align_corners=True,  # type: ignore
    )
    image_j_in_i_1 = torch.nn.functional.grid_sample(
        color_j[..., 1].double(), i_points_2d_j_norm, align_corners=True,  # type: ignore
    )
    image_j_in_i_2 = torch.nn.functional.grid_sample(
        color_j[..., 2].double(), i_points_2d_j_norm, align_corners=True,  # type: ignore
    )

    # Not take into account the black in the gray image of the first keyframe
    black_acceptance_0 = color_i[...,0] > 0
    black_acceptance_1 = color_i[...,1] > 0
    black_acceptance_2 = color_i[...,2] > 0

    # Default margins 12.
    width_acceptance = torch.bitwise_and(
        i_points_2d_j[..., 0] >= margins,
        i_points_2d_j[..., 0] < gray_j.shape[-1] - margins,
    ).unsqueeze(1)
    height_acceptance = torch.bitwise_and(
        i_points_2d_j[..., 1] >= margins,
        i_points_2d_j[..., 1] < gray_j.shape[-2] - margins,
    ).unsqueeze(1)
    projected_acceptance = torch.bitwise_and(
        torch.bitwise_and(black_acceptance_0, torch.bitwise_and(black_acceptance_1, black_acceptance_2)), torch.bitwise_and(width_acceptance, height_acceptance)
    )

    error = error_ij_masked(
        color_i=color_i,
        image_j_in_i_0=image_j_in_i_0,
        image_j_in_i_1=image_j_in_i_1,
        image_j_in_i_2=image_j_in_i_2,
        mask=projected_acceptance,
        saturation=saturation,
    )
    
    # Apply Huber loss to the error
    # error = huber_loss(error, delta=0.00001)
    # error = tukey_loss(error, c=1000)
    # error = charbonnier_loss(error, epsilon=1e-3)

    if plot:
        _plot_real_synth_error(
            gray_i.squeeze(0).squeeze(0).detach().clone().cpu().numpy(),
            image_j_in_i.squeeze(0).squeeze(0).detach().clone().cpu().numpy(),
            error.squeeze(0).detach().clone().cpu().numpy()
            * error[projected_acceptance].shape[0],
        )

    return error


def error_ij_masked(
    color_i: torch.Tensor, image_j_in_i_0: torch.Tensor, image_j_in_i_1: torch.Tensor, image_j_in_i_2: torch.Tensor, mask: torch.Tensor, saturation=50,
) -> torch.Tensor:
    """Function to estimate the masked error

    Args:
        gray_i (torch.Tensor): image
        image_j_in_i (torch.Tensor): coordinates of points in image j represented in image i
        mask (torch.Tensor): points taken into consideration

    Returns:
        torch.Tensor: final error [HxW]
    """
    color_i_0 = color_i[..., 0]
    color_i_1 = color_i[..., 1]
    color_i_2 = color_i[..., 2]
    
    error_0 = color_i_0.new_zeros(image_j_in_i_0.size()).double()
    error_0[mask] = image_j_in_i_0[mask].double() - color_i_0[mask].double()
    
    error_1 = color_i_1.new_zeros(image_j_in_i_1.size()).double()
    error_1[mask] = image_j_in_i_1[mask].double() - color_i_1[mask].double()
    
    error_2 = color_i_2.new_zeros(image_j_in_i_2.size()).double()
    error_2[mask] = image_j_in_i_2[mask].double() - color_i_2[mask].double()
    
    error_0 = torch.clamp(error_0, -saturation, saturation)
    error_0 = error_0 / mask.int().sum(dim=2).sum(dim=2).unsqueeze(2).unsqueeze(2)
    error_0[torch.isnan(error_0)] = 0
    print(f"---- MAXIMUM VALUE OF ERROR::: {torch.max(error_0)}")
    
    error_1 = torch.clamp(error_1, -saturation, saturation)
    error_1 = error_1 / mask.int().sum(dim=2).sum(dim=2).unsqueeze(2).unsqueeze(2)
    error_1[torch.isnan(error_1)] = 0
    print(f"---- MAXIMUM VALUE OF ERROR::: {torch.max(error_1)}")
    
    error_2 = torch.clamp(error_2, -saturation, saturation)
    error_2 = error_2 / mask.int().sum(dim=2).sum(dim=2).unsqueeze(2).unsqueeze(2)
    error_2[torch.isnan(error_2)] = 0
    print(f"---- MAXIMUM VALUE OF ERROR::: {torch.max(error_2)}")

    return (error_0 + error_1 + error_2)/3
