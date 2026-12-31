"""Explicit conservative finite-volume solver on a Cartesian cell grid.

Internal heat transfer is computed only across faces shared by two material
cells. Exposed faces receive the selected boundary condition. One or more
independent heat sources can be active over their own time intervals.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np

from boundary import exposed_faces, boundary_conductance_per_face
from geometry import GeometryGrid
from heaters import Heater, build_heater_power_map


@dataclass
class SimulationResult:
    times: np.ndarray
    temperature_history: np.ndarray
    dt: float
    steps: int
    stability_limit: float
    source_cell_count: int
    source_q_w_m3: float
    source_power_map: np.ndarray
    source_mask: np.ndarray
    observation_index: tuple[int, int]
    heaters: tuple[Heater, ...]
    source_counts: tuple[int, ...]
    source_q_values: tuple[float, ...]
    source_power_maps: np.ndarray
    source_masks: np.ndarray


def _conductance_sum_per_cell(
    grid: GeometryGrid,
    mask: np.ndarray,
    k: float,
    thickness: float,
    face_masks: dict[str, np.ndarray],
    boundary_type: str,
    h_conv: float,
) -> np.ndarray:
    """Sum of all conductances connected to each cell, for a safe dt limit."""
    gx = k * grid.dy * thickness / grid.dx
    gy = k * grid.dx * thickness / grid.dy
    total_g = np.zeros(mask.shape, dtype=float)

    # Internal faces contribute one conductance to each of their two cells.
    pair_x = mask[:, :-1] & mask[:, 1:]
    total_g[:, :-1] += pair_x * gx
    total_g[:, 1:] += pair_x * gx
    pair_y = mask[:-1, :] & mask[1:, :]
    total_g[:-1, :] += pair_y * gy
    total_g[1:, :] += pair_y * gy

    boundary_g = boundary_conductance_per_face(
        boundary_type, k, h_conv, grid.dx, grid.dy, thickness
    )
    for side, face_mask in face_masks.items():
        total_g[face_mask] += boundary_g[side]
    return total_g


def _normalize_heaters(heater: Heater | Sequence[Heater]) -> tuple[Heater, ...]:
    """Accept one Heater (backward compatible) or a sequence of Heaters."""
    if isinstance(heater, Heater):
        heaters = (heater,)
    else:
        heaters = tuple(heater)
    if not heaters:
        raise ValueError("請至少在材料上選擇一個熱源位置。")
    if not all(isinstance(item, Heater) for item in heaters):
        raise TypeError("熱源清單中的每個項目都必須是 Heater 物件。")
    return heaters


def simulate_heat_transfer(
    grid: GeometryGrid,
    *,
    k: float,
    rho: float,
    cp: float,
    thickness: float,
    initial_temp_c: float,
    total_time_s: float,
    heater: Heater | Sequence[Heater],
    boundary_type: str = "絕熱",
    boundary_temp_c: float = 25.0,
    ambient_temp_c: float = 25.0,
    h_conv: float = 10.0,
    observation_x: float | None = None,
    observation_y: float | None = None,
    frame_count: int = 70,
    max_steps: int = 180_000,
    safety_factor: float = 0.45,
) -> SimulationResult:
    """Run the heat model and return a thinned history suitable for plotting."""
    if min(k, rho, cp, thickness, total_time_s) <= 0:
        raise ValueError("材料參數、厚度及模擬總時間都必須大於 0。")
    if boundary_type == "對流" and h_conv < 0:
        raise ValueError("對流熱傳係數不可小於 0。")

    heaters = _normalize_heaters(heater)
    mask = grid.mask
    capacity_per_cell = rho * cp * grid.dx * grid.dy * thickness  # J/K
    face_masks = exposed_faces(mask)

    # Build one power map per heater, then add them cell by cell.
    source_power_maps_list: list[np.ndarray] = []
    source_masks_list: list[np.ndarray] = []
    source_counts_list: list[int] = []
    source_q_values_list: list[float] = []
    for source in heaters:
        power_map, source_mask, count, source_q = build_heater_power_map(
            grid, source, thickness
        )
        source_power_maps_list.append(power_map)
        source_masks_list.append(source_mask)
        source_counts_list.append(count)
        source_q_values_list.append(source_q)

    source_power_maps = np.stack(source_power_maps_list, axis=0)
    source_masks = np.stack(source_masks_list, axis=0)
    source_power_map = np.sum(source_power_maps, axis=0)
    source_mask = np.any(source_masks, axis=0)
    source_count = int(np.count_nonzero(source_mask))
    total_source_power = float(sum(source.power_w for source in heaters))
    combined_heated_volume = source_count * grid.dx * grid.dy * thickness
    source_q = total_source_power / combined_heated_volume if combined_heated_volume else 0.0

    total_g = _conductance_sum_per_cell(
        grid, mask, k, thickness, face_masks, boundary_type, h_conv
    )
    max_rate = float(np.max(total_g[mask] / capacity_per_cell))
    stability_limit = (1.0 / max_rate) if max_rate > 0 else np.inf
    dt = min(total_time_s, safety_factor * stability_limit)
    if not np.isfinite(dt) or dt <= 0:
        dt = total_time_s
    steps = max(1, int(np.ceil(total_time_s / dt)))
    dt = total_time_s / steps  # exact final time, no partial last step
    if steps > max_steps:
        raise ValueError(
            f"目前條件需要 {steps:,} 個計算步驟，超過初版上限 {max_steps:,}。"
            "請降低網格數量、縮短模擬時間，或先改用熱擴散率較低的材料。"
        )

    # Use a compact set of snapshots for animation and temperature-time plots.
    n_frames = min(max(2, int(frame_count)), steps + 1)
    snapshot_steps = np.unique(np.linspace(0, steps, n_frames, dtype=int))
    snapshot_set = set(int(v) for v in snapshot_steps)
    history: list[np.ndarray] = []
    times: list[float] = []

    temperature = np.full(mask.shape, float(initial_temp_c), dtype=float)
    temperature[~mask] = 0.0
    if observation_x is None:
        observation_x = grid.lx / 2.0
    if observation_y is None:
        observation_y = grid.ly / 2.0
    rows, cols = np.where(mask)
    dist2 = (grid.X[rows, cols] - observation_x) ** 2 + (grid.Y[rows, cols] - observation_y) ** 2
    obs_flat = int(np.argmin(dist2))
    obs_idx = (int(rows[obs_flat]), int(cols[obs_flat]))

    if 0 in snapshot_set:
        snap = np.where(mask, temperature, np.nan)
        history.append(snap.copy())
        times.append(0.0)

    gx = k * grid.dy * thickness / grid.dx
    gy = k * grid.dx * thickness / grid.dy
    boundary_g = boundary_conductance_per_face(
        boundary_type, k, h_conv, grid.dx, grid.dy, thickness
    )

    for step in range(1, steps + 1):
        power = np.zeros(mask.shape, dtype=float)

        # Conserved pairwise heat flow between adjacent material cells.
        pair_x = mask[:, :-1] & mask[:, 1:]
        flux_x = gx * (temperature[:, 1:] - temperature[:, :-1])
        flux_x = np.where(pair_x, flux_x, 0.0)
        power[:, :-1] += flux_x
        power[:, 1:] -= flux_x

        pair_y = mask[:-1, :] & mask[1:, :]
        flux_y = gy * (temperature[1:, :] - temperature[:-1, :])
        flux_y = np.where(pair_y, flux_y, 0.0)
        power[:-1, :] += flux_y
        power[1:, :] -= flux_y

        # Boundary heat exchange on every exposed face.
        if boundary_type == "對流":
            for side, face_mask in face_masks.items():
                power[face_mask] += boundary_g[side] * (
                    ambient_temp_c - temperature[face_mask]
                )
        elif boundary_type == "固定溫度":
            for side, face_mask in face_masks.items():
                power[face_mask] += boundary_g[side] * (
                    boundary_temp_c - temperature[face_mask]
                )

        # Each heater contributes its own power map during its active interval.
        current_time = (step - 0.5) * dt
        for source, source_map in zip(heaters, source_power_maps):
            if source.start_s <= current_time < source.stop_s:
                power += source_map

        temperature[mask] += dt * power[mask] / capacity_per_cell
        temperature[~mask] = 0.0

        if step in snapshot_set:
            history.append(np.where(mask, temperature, np.nan).copy())
            times.append(step * dt)

    return SimulationResult(
        times=np.asarray(times, dtype=float),
        temperature_history=np.asarray(history, dtype=float),
        dt=float(dt),
        steps=steps,
        stability_limit=float(stability_limit),
        source_cell_count=source_count,
        source_q_w_m3=float(source_q),
        source_power_map=source_power_map,
        source_mask=source_mask,
        observation_index=obs_idx,
        heaters=heaters,
        source_counts=tuple(source_counts_list),
        source_q_values=tuple(float(value) for value in source_q_values_list),
        source_power_maps=source_power_maps,
        source_masks=source_masks,
    )
