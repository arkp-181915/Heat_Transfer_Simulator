import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry import build_geometry
from selection import selection_points_to_cell


def _grid_and_cells():
    grid = build_geometry("正方形", 0.1, 0.1, 11, 11)
    rows, cols = np.where(grid.mask)
    return grid, rows, cols


def test_selection_customdata_as_list():
    grid, rows, cols = _grid_and_cells()
    expected = (int(rows[4]), int(cols[4]))
    point = {"customdata": [expected[0], expected[1]], "curve_number": 0}
    assert selection_points_to_cell([point], valid_rows=rows, valid_cols=cols, grid=grid) == expected


def test_selection_customdata_as_string_key_mapping():
    grid, rows, cols = _grid_and_cells()
    expected = (int(rows[5]), int(cols[6]))
    point = {"customdata": {"0": expected[0], "1": expected[1]}}
    assert selection_points_to_cell([point], valid_rows=rows, valid_cols=cols, grid=grid) == expected


def test_selection_customdata_as_named_mapping():
    grid, rows, cols = _grid_and_cells()
    expected = (int(rows[2]), int(cols[3]))
    point = {"customdata": {"row": expected[0], "col": expected[1]}}
    assert selection_points_to_cell([point], valid_rows=rows, valid_cols=cols, grid=grid) == expected


def test_selection_falls_back_to_point_index():
    grid, rows, cols = _grid_and_cells()
    idx = 12
    expected = (int(rows[idx]), int(cols[idx]))
    point = {"curve_number": 0, "point_index": idx}
    assert selection_points_to_cell([point], valid_rows=rows, valid_cols=cols, grid=grid) == expected


def test_selection_falls_back_to_xy_coordinates():
    grid, rows, cols = _grid_and_cells()
    idx = 20
    expected = (int(rows[idx]), int(cols[idx]))
    point = {"curve_number": 0, "x": float(grid.X[expected] * 1000), "y": float(grid.Y[expected] * 1000)}
    assert selection_points_to_cell([point], valid_rows=rows, valid_cols=cols, grid=grid) == expected


def test_non_material_customdata_is_rejected():
    grid = build_geometry("圓形", 0.1, 0.1, 21, 21, circle_radius=0.025)
    rows, cols = np.where(grid.mask)
    outside = np.argwhere(~grid.mask)[0]
    point = {"customdata": [int(outside[0]), int(outside[1])], "curve_number": 0}
    assert selection_points_to_cell([point], valid_rows=rows, valid_cols=cols, grid=grid) is None
