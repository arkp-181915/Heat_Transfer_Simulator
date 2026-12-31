"""Approximate room-temperature material properties used by the demo."""
from __future__ import annotations

MATERIALS: dict[str, dict[str, float]] = {
    "銅": {"k": 401.0, "rho": 8960.0, "cp": 385.0},
    "鋁": {"k": 237.0, "rho": 2700.0, "cp": 900.0},
    "不鏽鋼（近似）": {"k": 16.0, "rho": 8000.0, "cp": 500.0},
}


def get_material(name: str) -> dict[str, float]:
    if name not in MATERIALS:
        raise KeyError(f"找不到材料：{name}")
    return MATERIALS[name].copy()


def thermal_diffusivity(k: float, rho: float, cp: float) -> float:
    if k <= 0 or rho <= 0 or cp <= 0:
        raise ValueError("k、密度及比熱容都必須大於 0。")
    return k / (rho * cp)
