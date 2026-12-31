"""Geometry helpers for the 2-D heat-transfer simulator.

The plate is represented by cell-centred Cartesian control volumes.  The
boolean mask identifies which cell centres belong to the material.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GeometryGrid:
    x: np.ndarray                 # 1-D x coordinates of cell centres, m
    y: np.ndarray                 # 1-D y coordinates of cell centres, m
    X: np.ndarray                 # 2-D x coordinate mesh, m
    Y: np.ndarray                 # 2-D y coordinate mesh, m
    mask: np.ndarray              # True where material exists
    dx: float
    dy: float
    lx: float
    ly: float
    shape_name: str


def build_geometry(
    shape: str,
    lx: float,
    ly: float,
    nx: int = 61,
    ny: int = 61,
    *,
    circle_radius: float | None = None,
    l_leg_width: float | None = None,
    ring_inner_radius: float | None = None,
    ring_outer_radius: float | None = None,
) -> GeometryGrid:
    """Build a cell-centred grid and mask for a supported plate geometry.

    Coordinates are measured from the lower-left corner of the rectangular
    computational domain.  Curved boundaries are approximated by a staircase
    on the Cartesian grid.
    """
    if lx <= 0 or ly <= 0:
        raise ValueError("材料長度與寬度必須大於 0。")
    if nx < 5 or ny < 5:
        raise ValueError("網格數量至少需要 5 × 5。")

    dx = lx / nx
    dy = ly / ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y)
    cx, cy = lx / 2.0, ly / 2.0

    if shape in ("正方形", "長方形"):
        mask = np.ones((ny, nx), dtype=bool)
    elif shape == "圓形":
        radius = circle_radius if circle_radius is not None else 0.45 * min(lx, ly)
        if radius <= 0 or radius > 0.5 * min(lx, ly):
            raise ValueError("圓形半徑必須大於 0，且不能超過計算區域短邊的一半。")
        mask = (X - cx) ** 2 + (Y - cy) ** 2 <= radius**2
    elif shape == "L 形":
        width = l_leg_width if l_leg_width is not None else 0.30 * min(lx, ly)
        if width <= 0 or width >= min(lx, ly):
            raise ValueError("L 形兩條支臂的寬度必須大於 0 且小於材料短邊。")
        # L shape: a vertical bar on the left joined to a horizontal bar below.
        mask = (X <= width) | (Y <= width)
    elif shape == "環形":
        r_out = ring_outer_radius if ring_outer_radius is not None else 0.45 * min(lx, ly)
        r_in = ring_inner_radius if ring_inner_radius is not None else 0.18 * min(lx, ly)
        if not (0 < r_in < r_out <= 0.5 * min(lx, ly)):
            raise ValueError("環形半徑需符合：0 < 內半徑 < 外半徑 ≤ 計算區域短邊的一半。")
        r2 = (X - cx) ** 2 + (Y - cy) ** 2
        mask = (r2 >= r_in**2) & (r2 <= r_out**2)
    else:
        raise ValueError(f"不支援的材料形狀：{shape}")

    if not np.any(mask):
        raise ValueError("目前網格太粗，沒有任何網格中心落在材料內。請增加網格數量或調整尺寸。")

    return GeometryGrid(
        x=x, y=y, X=X, Y=Y, mask=mask,
        dx=dx, dy=dy, lx=lx, ly=ly, shape_name=shape,
    )


def nearest_material_cell(grid: GeometryGrid, x_m: float, y_m: float) -> tuple[int, int]:
    """Return (row, column) of the nearest material cell centre."""
    rows, cols = np.where(grid.mask)
    distances = (grid.X[rows, cols] - x_m) ** 2 + (grid.Y[rows, cols] - y_m) ** 2
    idx = int(np.argmin(distances))
    return int(rows[idx]), int(cols[idx])


def is_point_inside_material(grid: GeometryGrid, x_m: float, y_m: float) -> bool:
    """Check whether a coordinate falls inside the material's represented cells."""
    col = int(np.floor(x_m / grid.dx))
    row = int(np.floor(y_m / grid.dy))
    if row < 0 or row >= grid.mask.shape[0] or col < 0 or col >= grid.mask.shape[1]:
        return False
    return bool(grid.mask[row, col])
