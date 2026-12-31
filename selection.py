"""Utilities for normalizing Streamlit/Plotly point-selection payloads."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _as_cell_pair(customdata: Any) -> tuple[int, int] | None:
    """Extract (row, col) from list-, ndarray-, or mapping-style customdata.

    Plotly selection payloads may serialize NumPy customdata as a sequence or
    as a mapping with string keys such as {"0": row, "1": col}. Support both.
    """
    try:
        if isinstance(customdata, Mapping):
            key_pairs = (
                ("row", "col"),
                ("row", "column"),
                ("row_index", "col_index"),
                ("0", "1"),
                (0, 1),
                ("i", "j"),
            )
            for row_key, col_key in key_pairs:
                if row_key in customdata and col_key in customdata:
                    return int(customdata[row_key]), int(customdata[col_key])
            return None

        if hasattr(customdata, "tolist"):
            customdata = customdata.tolist()

        if isinstance(customdata, (list, tuple)) and len(customdata) >= 2:
            return int(customdata[0]), int(customdata[1])
    except (TypeError, ValueError, KeyError, IndexError):
        return None
    return None


def selection_points_to_cell(
    points: Any,
    *,
    valid_rows: np.ndarray,
    valid_cols: np.ndarray,
    grid: Any,
) -> tuple[int, int] | None:
    """Convert a Plotly selection event's points to a material (row, col).

    Priority:
      1. customdata as a mapping or sequence;
      2. point_index/point_number for the first (material-grid) trace;
      3. x/y data coordinates mapped to the nearest material cell.

    Returns None when no usable material-grid point is present.
    """
    if not points:
        return None

    for point in reversed(points):
        if not isinstance(point, Mapping):
            continue

        cell = _as_cell_pair(point.get("customdata"))
        if cell is not None:
            row, col = cell
            if 0 <= row < grid.mask.shape[0] and 0 <= col < grid.mask.shape[1]:
                if bool(grid.mask[row, col]):
                    return row, col

        curve_number = point.get("curve_number", point.get("curveNumber"))
        if curve_number is not None:
            try:
                if int(curve_number) != 0:
                    continue
            except (TypeError, ValueError):
                continue

        point_index = point.get(
            "point_index",
            point.get("point_number", point.get("pointNumber")),
        )
        if point_index is not None:
            try:
                idx = int(point_index)
                if 0 <= idx < len(valid_rows):
                    row, col = int(valid_rows[idx]), int(valid_cols[idx])
                    if bool(grid.mask[row, col]):
                        return row, col
            except (TypeError, ValueError, IndexError):
                pass

        # Some event payloads omit customdata and point index but retain x/y.
        x_value, y_value = point.get("x"), point.get("y")
        if x_value is not None and y_value is not None and len(valid_rows):
            try:
                x_value = float(x_value) / 1000.0  # picker axes are in mm
                y_value = float(y_value) / 1000.0
                x_cells = grid.X[valid_rows, valid_cols]
                y_cells = grid.Y[valid_rows, valid_cols]
                distances_squared = (x_cells - x_value) ** 2 + (y_cells - y_value) ** 2
                nearest = int(np.argmin(distances_squared))
                row, col = int(valid_rows[nearest]), int(valid_cols[nearest])
                return row, col
            except (TypeError, ValueError, IndexError):
                pass

    return None
