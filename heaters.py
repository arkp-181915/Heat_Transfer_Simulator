"""Heat-source definitions and power-conserving source distribution."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from geometry import GeometryGrid


@dataclass(frozen=True)
class Heater:
    """A circular heat source with a fixed total power and active time window."""

    x: float                 # source centre x-coordinate, m
    y: float                 # source centre y-coordinate, m
    power_w: float           # total heater power, W
    radius: float            # circular source radius, m
    start_s: float = 0.0
    stop_s: float = 60.0


def build_heater_power_map(
    grid: GeometryGrid,
    heater: Heater,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Return per-cell power [W], active source mask, cell count and Q [W/m³].

    The entered total power is divided equally among all valid material cells
    inside the circular heater footprint. The sum of the returned cell powers
    equals the entered heater power (up to floating-point precision).
    """
    if heater.power_w < 0:
        raise ValueError("加熱功率不可小於 0。")
    if heater.radius <= 0:
        raise ValueError("加熱區域半徑必須大於 0。")
    if thickness <= 0:
        raise ValueError("材料厚度必須大於 0。")
    if heater.start_s < 0 or heater.stop_s < 0:
        raise ValueError("加熱時間不可小於 0。")
    if heater.stop_s < heater.start_s:
        raise ValueError("停止加熱時間不可早於開始加熱時間。")

    source_mask = (
        grid.mask
        & ((grid.X - heater.x) ** 2 + (grid.Y - heater.y) ** 2 <= heater.radius**2)
    )
    count = int(np.count_nonzero(source_mask))
    if count == 0:
        raise ValueError(
            "加熱區域沒有覆蓋任何材料網格。請將熱源點選在材料內，或增加加熱半徑／網格數量。"
        )

    cell_volume = grid.dx * grid.dy * thickness
    heated_volume = count * cell_volume
    q_volumetric = heater.power_w / heated_volume if heater.power_w else 0.0
    power_map = np.zeros_like(grid.X, dtype=float)
    power_map[source_mask] = heater.power_w / count
    return power_map, source_mask, count, q_volumetric
