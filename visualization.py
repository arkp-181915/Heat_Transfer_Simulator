"""Plotly visualizations for temperature fields and time histories."""
from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import plotly.graph_objects as go
from geometry import GeometryGrid
from heat_solver import SimulationResult
from heaters import Heater


_HEATER_COLORS = ["#FFFFFF", "#00E5FF", "#FF4FA3", "#A6FF4D", "#FFC04D", "#B69CFF", "#FF7866"]


def _normalize_heaters(heater: Heater | Sequence[Heater]) -> tuple[Heater, ...]:
    if isinstance(heater, Heater):
        return (heater,)
    return tuple(heater)


def temperature_animation(
    grid: GeometryGrid,
    result: SimulationResult,
    heater: Heater | Sequence[Heater],
    color_min_c: float = 20.0,
    color_max_c: float = 100.0,
) -> go.Figure:
    """Create a temperature animation using a shared, fixed color range.

    The same color_min_c/color_max_c pair should be used when comparing
    different materials or simulation runs. Values outside this range are
    clipped to the end colors for display only; the simulation data is unchanged.
    One or more heat sources are marked on the temperature field.
    """
    if not np.isfinite(color_min_c) or not np.isfinite(color_max_c):
        raise ValueError("色階上下限必須是有限數值。")
    if color_min_c >= color_max_c:
        raise ValueError("色階最低溫度必須小於最高溫度。")

    heaters = _normalize_heaters(heater)
    frames_data = result.temperature_history
    zmin = float(color_min_c)
    zmax = float(color_max_c)

    x_mm = grid.x * 1000.0
    y_mm = grid.y * 1000.0
    initial = go.Heatmap(
        x=x_mm, y=y_mm, z=frames_data[0],
        colorscale="Turbo", zmin=zmin, zmax=zmax, zauto=False,
        colorbar={"title": "溫度 (°C)"},
        hovertemplate="x=%{x:.1f} mm<br>y=%{y:.1f} mm<br>T=%{z:.2f} °C<extra></extra>",
        connectgaps=False,
    )
    fig = go.Figure(data=[initial])

    # Mark every heater centre and its nominal circular footprint.
    theta = np.linspace(0, 2 * np.pi, 100)
    for index, source in enumerate(heaters):
        color = _HEATER_COLORS[index % len(_HEATER_COLORS)]
        label = f"熱源 {index + 1}"
        fig.add_trace(go.Scatter(
            x=[source.x * 1000.0], y=[source.y * 1000.0],
            mode="markers+text", name=f"{label}中心",
            text=[str(index + 1)], textposition="top center",
            marker={"symbol": "x", "size": 13, "color": color, "line": {"width": 2}},
            hovertemplate=f"{label}中心<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=(source.x + source.radius * np.cos(theta)) * 1000.0,
            y=(source.y + source.radius * np.sin(theta)) * 1000.0,
            mode="lines", name=f"{label}範圍",
            line={"color": color, "dash": "dot", "width": 1.5},
            hoverinfo="skip",
        ))

    frames = [
        go.Frame(
            name=str(i),
            data=[go.Heatmap(
                z=frames_data[i], zmin=zmin, zmax=zmax, zauto=False,
                colorscale="Turbo",
            )],
            traces=[0],
            layout=go.Layout(title_text=f"二維溫度分布｜t = {result.times[i]:.2f} s"),
        )
        for i in range(len(result.times))
    ]
    fig.frames = frames
    slider_steps = [
        {
            "method": "animate",
            "label": f"{time_value:.1f}",
            "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}],
        }
        for i, time_value in enumerate(result.times)
    ]
    fig.update_layout(
        title=f"二維溫度分布｜t = {result.times[0]:.2f} s",
        xaxis_title="x 座標 (mm)", yaxis_title="y 座標 (mm)",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        height=600,
        margin={"l": 30, "r": 30, "t": 70, "b": 40},
        legend={"orientation": "h", "y": 1.08, "x": 0},
        updatemenus=[{
            "type": "buttons", "direction": "left", "x": 0.02, "y": 1.16,
            "buttons": [
                {"label": "播放", "method": "animate", "args": [None, {"frame": {"duration": 120, "redraw": True}, "fromcurrent": True}]},
                {"label": "暫停", "method": "animate", "args": [[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}, "transition": {"duration": 0}}]},
            ],
        }],
        sliders=[{
            "active": 0, "x": 0.10, "y": 0, "len": 0.88,
            "currentvalue": {"prefix": "時間 (s)："},
            "steps": slider_steps,
        }],
    )
    return fig


def temperature_curve(result: SimulationResult) -> go.Figure:
    row, col = result.observation_index
    values = result.temperature_history[:, row, col]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=result.times, y=values, mode="lines+markers", name="監測點溫度",
        line={"width": 2},
    ))
    fig.update_layout(
        title="監測位置的溫度—時間曲線",
        xaxis_title="時間 (s)", yaxis_title="溫度 (°C)",
        height=360, margin={"l": 30, "r": 25, "t": 55, "b": 40},
    )
    return fig
