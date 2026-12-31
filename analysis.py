"""Small helper functions for simulation summaries and CSV export."""
from __future__ import annotations
import numpy as np
import pandas as pd
from geometry import GeometryGrid
from heat_solver import SimulationResult


def final_statistics(grid: GeometryGrid, result: SimulationResult) -> dict[str, float]:
    final = result.temperature_history[-1]
    values = final[np.isfinite(final)]
    return {
        "最高溫度 (°C)": float(np.max(values)),
        "最低溫度 (°C)": float(np.min(values)),
        "平均溫度 (°C)": float(np.mean(values)),
    }


def final_field_dataframe(grid: GeometryGrid, result: SimulationResult) -> pd.DataFrame:
    final = result.temperature_history[-1]
    X, Y = np.meshgrid(grid.x, grid.y)
    return pd.DataFrame({
        "x_m": X[grid.mask],
        "y_m": Y[grid.mask],
        "x_mm": X[grid.mask] * 1000.0,
        "y_mm": Y[grid.mask] * 1000.0,
        "temperature_C": final[grid.mask],
    })


def observation_dataframe(result: SimulationResult) -> pd.DataFrame:
    row, col = result.observation_index
    return pd.DataFrame({
        "time_s": result.times,
        "temperature_C": result.temperature_history[:, row, col],
    })
