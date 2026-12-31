import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry import build_geometry
from heaters import Heater
from heat_solver import simulate_heat_transfer
from visualization import temperature_animation


def test_temperature_animation_uses_shared_fixed_color_range():
    grid = build_geometry("正方形", 0.1, 0.1, 21, 21)
    heater = Heater(0.05, 0.05, 1.0, 0.015, 0.0, 0.5)
    result = simulate_heat_transfer(
        grid, k=100, rho=5000, cp=500, thickness=0.005,
        initial_temp_c=25, total_time_s=0.5, heater=heater,
        boundary_type="絕熱", frame_count=4,
    )

    fig = temperature_animation(
        grid, result, heater, color_min_c=10.0, color_max_c=80.0
    )

    assert fig.data[0].zmin == 10.0
    assert fig.data[0].zmax == 80.0
    assert fig.data[0].zauto is False
    for frame in fig.frames:
        assert frame.data[0].zmin == 10.0
        assert frame.data[0].zmax == 80.0
        assert frame.data[0].zauto is False


def test_temperature_animation_rejects_invalid_color_range():
    grid = build_geometry("正方形", 0.1, 0.1, 21, 21)
    heater = Heater(0.05, 0.05, 0.0, 0.015, 0.0, 0.5)
    result = simulate_heat_transfer(
        grid, k=100, rho=5000, cp=500, thickness=0.005,
        initial_temp_c=25, total_time_s=0.5, heater=heater,
        boundary_type="絕熱", frame_count=3,
    )

    import pytest
    with pytest.raises(ValueError):
        temperature_animation(grid, result, heater, color_min_c=80.0, color_max_c=10.0)


def test_temperature_animation_marks_multiple_heaters():
    grid = build_geometry("正方形", 0.1, 0.1, 21, 21)
    heaters = [
        Heater(0.03, 0.03, 1.0, 0.012, 0.0, 0.5),
        Heater(0.07, 0.07, 1.0, 0.012, 0.0, 0.5),
    ]
    result = simulate_heat_transfer(
        grid, k=100, rho=5000, cp=500, thickness=0.005,
        initial_temp_c=25, total_time_s=0.5, heater=heaters,
        boundary_type="絕熱", frame_count=4,
    )

    fig = temperature_animation(grid, result, heaters, 10.0, 80.0)
    heater_names = [trace.name for trace in fig.data if trace.name and trace.name.startswith("熱源")]
    assert "熱源 1中心" in heater_names
    assert "熱源 2中心" in heater_names
