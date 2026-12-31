import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry import build_geometry


def test_all_supported_shapes_have_material_cells():
    shapes = ["正方形", "長方形", "圓形", "L 形", "環形"]
    for shape in shapes:
        grid = build_geometry(
            shape, 0.12, 0.12, 51, 51,
            circle_radius=0.045,
            l_leg_width=0.035,
            ring_inner_radius=0.018,
            ring_outer_radius=0.052,
        )
        assert grid.mask.any()
        assert grid.mask.shape == (51, 51)
