"""Boundary-face masks and boundary-condition helpers."""
from __future__ import annotations
import numpy as np


def exposed_faces(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Return active cells that have an exposed left/right/bottom/top face.

    A face is exposed when the adjacent cell is outside the computational
    domain or is not part of the material.  Curved boundaries are therefore
    represented as stair-step boundaries on the Cartesian grid.
    """
    left = mask.copy()
    left[:, 1:] &= ~mask[:, :-1]

    right = mask.copy()
    right[:, :-1] &= ~mask[:, 1:]

    bottom = mask.copy()
    bottom[1:, :] &= ~mask[:-1, :]

    top = mask.copy()
    top[:-1, :] &= ~mask[1:, :]

    return {"left": left, "right": right, "bottom": bottom, "top": top}


def boundary_conductance_per_face(
    boundary_type: str,
    k: float,
    h_conv: float,
    dx: float,
    dy: float,
    thickness: float,
) -> dict[str, float]:
    """Conductance [W/K] from a boundary cell centre to each exposed face."""
    if boundary_type == "絕熱":
        return {key: 0.0 for key in ("left", "right", "bottom", "top")}
    if boundary_type == "對流":
        return {
            "left": h_conv * dy * thickness,
            "right": h_conv * dy * thickness,
            "bottom": h_conv * dx * thickness,
            "top": h_conv * dx * thickness,
        }
    if boundary_type == "固定溫度":
        # Boundary temperature is located half a cell away from the cell centre.
        return {
            "left": 2.0 * k * dy * thickness / dx,
            "right": 2.0 * k * dy * thickness / dx,
            "bottom": 2.0 * k * dx * thickness / dy,
            "top": 2.0 * k * dx * thickness / dy,
        }
    raise ValueError(f"不支援的邊界條件：{boundary_type}")
