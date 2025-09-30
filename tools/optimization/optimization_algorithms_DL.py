import time
from typing import Optional, Callable, Dict, Union

import torch
from logzero import logger

def dogleg_step(
    jac: torch.Tensor, 
    error: torch.Tensor, 
    radius: float
) -> torch.Tensor:
    # Ensure the tensors are of type float
    jac = jac.float()
    error = error.float()
    
    g = jac.T @ error
    B = jac.T @ jac

    pB = -torch.linalg.solve(B, g)
    pU = -(g @ g) / (g @ B @ g) * g

    if torch.norm(pB) <= radius:
        return pB
    elif torch.norm(pU) >= radius:
        return (radius / torch.norm(pU)) * pU
    else:
        tau = torch.sqrt((radius ** 2 - torch.norm(pU) ** 2) / torch.norm(pB - pU) ** 2)
        return pU + tau * (pB - pU)

def check_nan_inf(tensor: torch.Tensor, name: str) -> None:
    if torch.isnan(tensor).any():
        raise ValueError(f"{name} contains NaN values.")
    if torch.isinf(tensor).any():
        raise ValueError(f"{name} contains Inf values.")

def dogleg(
    fun: Callable[[Union[Dict[str, torch.Tensor], torch.Tensor]], torch.Tensor],
    frames_to_parameters: Callable[[], Dict[str, torch.Tensor]],
    update_frames: Callable[[Dict[str, torch.Tensor]], None],
    estimate_jacobian: Callable[
        [Dict[str, torch.Tensor], Optional[torch.Tensor]], torch.Tensor
    ],
    max_ite=10,
    initial_radius=10.0,
    radius_max=1000.0,
    eta=0.15,
    verbose: bool = True,
):
    keep_going = True
    it = 0
    radius = initial_radius

    while keep_going:
        x_o = frames_to_parameters()
        error_o = fun(x_o).float()
        check_nan_inf(error_o, "error_o")
        
        jac = estimate_jacobian(x_o, error_o).float()
        check_nan_inf(jac, "jac")
        
        step = dogleg_step(jac, error_o, radius)
        check_nan_inf(step, "step")

        idx = 0
        x = dict()
        for key, x_ in x_o.items():
            x[key] = x_ + step[idx : idx + x_.numel()].reshape(x_.shape)
            idx += x_.numel()

        error = fun(x).float()
        check_nan_inf(error, "error")
        
        norm_o = torch.dot(error_o, error_o)
        norm = torch.dot(error, error)
        reduction_ratio = (norm_o - norm) / (0.5 * step @ (jac.T @ error_o))
        check_nan_inf(reduction_ratio, "reduction_ratio")

        if reduction_ratio < 0.25:
            radius = 0.25 * radius
        elif reduction_ratio > 0.75 and torch.norm(step) == radius:
            radius = min(2 * radius, radius_max)

        if True: #reduction_ratio > eta:
            update_frames(x)
            norm_o = norm

        if verbose:
            logger.info(
                f"Iteration: {it:d}; Cost function {norm.cpu().detach().numpy():.5f}; "
                f"Last Cost function {norm_o.cpu().detach().numpy():.5f}; "
                f"Reduction Ratio: {reduction_ratio.cpu().detach().numpy():.7f}; "
                f"Trust Region Radius: {radius:.5f}"
            )
            it += 1

        if it >= max_ite or torch.abs(norm - norm_o) < 1e-8:
            keep_going = False
            return norm_o
