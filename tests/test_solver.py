import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from geometry import build_geometry
from heaters import Heater, build_heater_power_map
from heat_solver import simulate_heat_transfer


def test_heater_power_is_conserved():
    grid = build_geometry("正方形", 0.1, 0.1, 41, 41)
    heater = Heater(0.05, 0.05, 8.0, 0.012, 0.0, 10.0)
    power_map, source_mask, count, q = build_heater_power_map(grid, heater, 0.005)
    assert count > 0
    assert np.isclose(power_map.sum(), 8.0)
    assert np.isclose(q * count * grid.dx * grid.dy * 0.005, 8.0)


def test_uniform_temperature_stays_constant_without_source():
    grid = build_geometry("正方形", 0.1, 0.1, 21, 21)
    heater = Heater(0.05, 0.05, 0.0, 0.01, 0.0, 1.0)
    result = simulate_heat_transfer(
        grid, k=200, rho=5000, cp=500, thickness=0.005,
        initial_temp_c=30, total_time_s=1, heater=heater,
        boundary_type="絕熱", frame_count=5,
    )
    finite = result.temperature_history[np.isfinite(result.temperature_history)]
    assert np.allclose(finite, 30.0)


def test_local_heater_increases_temperature():
    grid = build_geometry("正方形", 0.1, 0.1, 31, 31)
    heater = Heater(0.05, 0.05, 5.0, 0.012, 0.0, 1.0)
    result = simulate_heat_transfer(
        grid, k=80, rho=2700, cp=900, thickness=0.005,
        initial_temp_c=25, total_time_s=1, heater=heater,
        boundary_type="絕熱", frame_count=5,
    )
    assert np.nanmax(result.temperature_history[-1]) > 25.0


def test_multiple_heaters_are_additive_and_power_is_conserved():
    grid = build_geometry("正方形", 0.1, 0.1, 41, 41)
    heaters = [
        Heater(0.025, 0.025, 4.0, 0.010, 0.0, 2.0),
        Heater(0.075, 0.075, 6.0, 0.010, 0.0, 2.0),
    ]
    result = simulate_heat_transfer(
        grid, k=100, rho=5000, cp=500, thickness=0.005,
        initial_temp_c=25, total_time_s=1.0, heater=heaters,
        boundary_type="絕熱", frame_count=5,
    )

    assert len(result.heaters) == 2
    assert result.source_power_maps.shape == (2, 41, 41)
    assert np.isclose(result.source_power_maps[0].sum(), 4.0)
    assert np.isclose(result.source_power_maps[1].sum(), 6.0)
    assert np.isclose(result.source_power_map.sum(), 10.0)
    assert result.source_mask.sum() > 0
    assert len(result.source_counts) == 2
    assert np.nanmax(result.temperature_history[-1]) > 25.0


def test_overlapping_heaters_add_power_in_shared_cells():
    grid = build_geometry("正方形", 0.1, 0.1, 31, 31)
    heaters = [
        Heater(0.05, 0.05, 3.0, 0.015, 0.0, 1.0),
        Heater(0.05, 0.05, 7.0, 0.015, 0.0, 1.0),
    ]
    result = simulate_heat_transfer(
        grid, k=100, rho=5000, cp=500, thickness=0.005,
        initial_temp_c=25, total_time_s=0.5, heater=heaters,
        boundary_type="絕熱", frame_count=4,
    )

    assert np.isclose(result.source_power_map.sum(), 10.0)
    assert np.allclose(result.source_power_maps[0] / 3.0, result.source_power_maps[1] / 7.0)
