"""Streamlit front end for the Interactive Heat Transfer Simulator."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from geometry import build_geometry, nearest_material_cell, is_point_inside_material
from materials import MATERIALS, get_material
from heaters import Heater, build_heater_power_map
from heat_solver import simulate_heat_transfer
from visualization import temperature_animation, temperature_curve
from analysis import final_statistics, final_field_dataframe, observation_dataframe
from selection import selection_points_to_cell


st.set_page_config(page_title="二維熱傳導模擬器", page_icon="🌡️", layout="wide")
st.title("🌡️ 可自訂形狀與多熱源位置的二維熱傳導模擬器")
st.write(
    "選擇材料形狀與物性，再直接用滑鼠點擊材料網格新增熱源；"
    "可以設定多個熱源，觀察不同位置的熱量如何擴散。"
)
st.info(
    "模型假設材料均勻且各向同性，使用顯式保守有限體積法。"
    "不規則形狀以方形網格近似；曲線邊界會呈現階梯狀。"
)

# Streamlit reruns the script after widget interactions. Session State keeps
# the heater list and the latest simulation available between those reruns.
if "heaters" not in st.session_state:
    st.session_state["heaters"] = []
if "simulation_payload" not in st.session_state:
    st.session_state["simulation_payload"] = None
if "picker_generation" not in st.session_state:
    st.session_state["picker_generation"] = 0
if "last_added_message" not in st.session_state:
    st.session_state["last_added_message"] = None



def _save_heater_at_cell(
    grid,
    row: int,
    col: int,
    power_w: float,
    radius_m: float,
    start_s: float,
    stop_s: float,
    thickness_m: float,
) -> Heater:
    """Validate and store a heater centered on one material grid cell."""
    if not (0 <= row < grid.mask.shape[0] and 0 <= col < grid.mask.shape[1]):
        raise ValueError("選取位置超出網格範圍。")
    if not grid.mask[row, col]:
        raise ValueError("所選位置不屬於材料區域，請重新選取。")

    new_heater = Heater(
        x=float(grid.X[row, col]),
        y=float(grid.Y[row, col]),
        power_w=float(power_w),
        radius=float(radius_m),
        start_s=float(start_s),
        stop_s=float(stop_s),
    )
    # Validate coverage before adding the heater to session state.
    build_heater_power_map(grid, new_heater, thickness_m)

    st.session_state["heaters"].append(new_heater)
    st.session_state["simulation_payload"] = None
    st.session_state["picker_generation"] += 1
    st.session_state["last_added_message"] = (
        f"已新增熱源 {len(st.session_state['heaters'])}："
        f"x = {new_heater.x * 1000:.1f} mm、y = {new_heater.y * 1000:.1f} mm、"
        f"功率 = {new_heater.power_w:g} W。"
    )
    return new_heater


def _geometry_picker_figure(grid, heaters: list[Heater]) -> tuple[go.Figure, np.ndarray, np.ndarray]:
    """Create a neatly aligned, click-friendly material grid.

    Marker size scales with grid resolution so neighboring cells do not
    overlap at high resolutions. Heater annotations are drawn on the plot,
    but hidden from the legend to prevent the legend from pushing the plot
    out of alignment as more heaters are added.
    """
    rows, cols = np.where(grid.mask)
    x_mm = grid.X[rows, cols] * 1000.0
    y_mm = grid.Y[rows, cols] * 1000.0

    fig = go.Figure()

    # The available plot height is about 430 px after margins. Scale the
    # selectable square markers to the approximate pixel distance between
    # neighboring grid centers. This avoids the large overlapping squares
    # that appeared with a fixed minimum marker size at 51x51 / 81x81 grids.
    grid_count = max(len(grid.x), len(grid.y))
    cell_pitch_px = 430.0 / max(grid_count - 1, 1)
    marker_size = max(3.0, min(18.0, cell_pitch_px * 0.72))

    fig.add_trace(go.Scatter(
        x=x_mm,
        y=y_mm,
        customdata=np.column_stack((rows, cols)),
        mode="markers",
        name="材料網格",
        showlegend=False,
        marker={
            "size": marker_size,
            "symbol": "square",
            "color": "#8FA7BA",
            "opacity": 0.72,
            "line": {"color": "#52677A", "width": 0.45},
        },
        selected={
            "marker": {
                "color": "#F59E0B",
                "opacity": 1.0,
                "size": marker_size + 1.5,
            }
        },
        unselected={"marker": {"opacity": 0.72}},
        hovertemplate=(
            "點擊此格新增熱源<br>"
            "x = %{x:.2f} mm<br>y = %{y:.2f} mm<br>"
            "列 = %{customdata[0]}，欄 = %{customdata[1]}"
            "<extra></extra>"
        ),
    ))

    palette = ["#D62728", "#00A6A6", "#C2185B", "#5B8C00", "#8E5CC2", "#D17A00"]
    theta = np.linspace(0, 2 * np.pi, 100)
    for index, source in enumerate(heaters):
        color = palette[index % len(palette)]
        fig.add_trace(go.Scatter(
            x=[source.x * 1000.0],
            y=[source.y * 1000.0],
            mode="markers+text",
            name=f"熱源 {index + 1}",
            showlegend=False,
            text=[str(index + 1)],
            textposition="top center",
            marker={"symbol": "x", "size": 13, "color": color, "line": {"width": 2}},
            hovertemplate=f"熱源 {index + 1}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=(source.x + source.radius * np.cos(theta)) * 1000.0,
            y=(source.y + source.radius * np.sin(theta)) * 1000.0,
            mode="lines",
            name=f"熱源 {index + 1} 範圍",
            showlegend=False,
            line={"color": color, "dash": "dot", "width": 1.4},
            hoverinfo="skip",
        ))

    fig.update_layout(
        autosize=True,
        height=540,
        clickmode="event+select",
        hovermode="closest",
        margin={"l": 55, "r": 25, "t": 20, "b": 55},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"size": 12},
    )
    fig.update_xaxes(
        title_text="x 座標 (mm)",
        range=[0, grid.lx * 1000.0],
        zeroline=False,
        showgrid=True,
        gridcolor="rgba(120, 130, 140, 0.16)",
        constrain="domain",
    )
    fig.update_yaxes(
        title_text="y 座標 (mm)",
        range=[0, grid.ly * 1000.0],
        zeroline=False,
        showgrid=True,
        gridcolor="rgba(120, 130, 140, 0.16)",
        scaleanchor="x",
        scaleratio=1,
        constrain="domain",
    )
    return fig, rows, cols


with st.sidebar:
    st.header("1. 材料形狀")
    shape = st.selectbox("選擇形狀", ["正方形", "長方形", "圓形", "L 形", "環形"])
    if shape == "正方形":
        side_mm = st.number_input("邊長 (mm)", min_value=30.0, max_value=300.0, value=120.0, step=5.0)
        lx = ly = side_mm / 1000.0
    else:
        lx_mm = st.number_input("計算區域長度 x (mm)", min_value=30.0, max_value=300.0, value=120.0, step=5.0)
        ly_mm = st.number_input("計算區域寬度 y (mm)", min_value=30.0, max_value=300.0, value=120.0, step=5.0)
        lx, ly = lx_mm / 1000.0, ly_mm / 1000.0

    circle_radius = None
    l_leg_width = None
    ring_inner_radius = None
    ring_outer_radius = None
    if shape == "圓形":
        default_r = 0.42 * min(lx, ly) * 1000.0
        circle_radius = st.number_input(
            "圓形半徑 (mm)", min_value=5.0, max_value=0.5 * min(lx, ly) * 1000.0,
            value=float(default_r), step=1.0
        ) / 1000.0
    elif shape == "L 形":
        l_leg_width = st.number_input(
            "L 形支臂寬度 (mm)", min_value=5.0, max_value=0.9 * min(lx, ly) * 1000.0,
            value=float(0.30 * min(lx, ly) * 1000.0), step=1.0
        ) / 1000.0
    elif shape == "環形":
        outer_max = 0.5 * min(lx, ly) * 1000.0
        ring_outer_radius = st.number_input(
            "環形外半徑 (mm)", min_value=10.0, max_value=float(outer_max),
            value=float(0.45 * min(lx, ly) * 1000.0), step=1.0
        ) / 1000.0
        ring_inner_radius = st.number_input(
            "環形內半徑 (mm)", min_value=1.0,
            max_value=float(max(2.0, ring_outer_radius * 1000.0 - 1.0)),
            value=float(min(0.18 * min(lx, ly) * 1000.0, ring_outer_radius * 1000.0 - 2.0)),
            step=1.0
        ) / 1000.0

    grid_n = st.select_slider("網格解析度", options=[21, 31, 41, 51, 61, 71, 81], value=51)

    # Build the geometry before displaying the main-page mouse picker.
    try:
        preview_grid = build_geometry(
            shape, lx, ly, grid_n, grid_n,
            circle_radius=circle_radius,
            l_leg_width=l_leg_width,
            ring_inner_radius=ring_inner_radius,
            ring_outer_radius=ring_outer_radius,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    st.header("2. 材料性質")
    material_name = st.selectbox("材料", list(MATERIALS.keys()) + ["自訂材料"])
    if material_name == "自訂材料":
        k = st.number_input("熱傳導係數 k (W/m·K)", min_value=0.1, value=200.0, step=1.0)
        rho = st.number_input("密度 ρ (kg/m³)", min_value=1.0, value=5000.0, step=100.0)
        cp = st.number_input("比熱容 cp (J/kg·K)", min_value=1.0, value=500.0, step=10.0)
    else:
        props = get_material(material_name)
        k, rho, cp = props["k"], props["rho"], props["cp"]
        st.caption(f"k = {k:g} W/(m·K)　ρ = {rho:g} kg/m³　cp = {cp:g} J/(kg·K)")
    thickness_mm = st.number_input("材料厚度 (mm)", min_value=0.5, max_value=50.0, value=5.0, step=0.5)
    thickness = thickness_mm / 1000.0
    initial_temp = st.number_input("初始溫度 (°C)", min_value=-50.0, max_value=500.0, value=25.0, step=1.0)

    st.header("3. 新增熱源設定")
    st.caption("先設定下一個熱源的功率、範圍與作用時間，再到主畫面點擊材料網格。每次點擊會新增一個熱源。")
    heater_radius_mm = st.number_input("加熱區域半徑 (mm)", min_value=1.0, max_value=40.0, value=8.0, step=1.0)
    heater_power = st.number_input("總加熱功率 (W)", min_value=0.0, max_value=500.0, value=5.0, step=0.5)
    total_time = st.number_input("模擬總時間 (s)", min_value=1.0, max_value=600.0, value=60.0, step=1.0)
    heater_start = st.number_input("此熱源開始加熱時間 (s)", min_value=0.0, max_value=float(total_time), value=0.0, step=1.0)
    heater_stop = st.number_input("此熱源停止加熱時間 (s)", min_value=float(heater_start), max_value=float(total_time), value=float(total_time), step=1.0)

    st.header("4. 邊界條件")
    boundary_type = st.selectbox("邊界條件", ["絕熱", "對流", "固定溫度"])
    boundary_temp = 25.0
    ambient_temp = 25.0
    h_conv = 10.0
    if boundary_type == "對流":
        ambient_temp = st.number_input("環境溫度 (°C)", value=25.0, step=1.0)
        h_conv = st.number_input("對流熱傳係數 h (W/m²·K)", min_value=0.0, value=10.0, step=1.0)
    elif boundary_type == "固定溫度":
        boundary_temp = st.number_input("邊界固定溫度 (°C)", value=25.0, step=1.0)

    st.header("5. 監測位置")
    obs_x_mm = st.number_input("監測點 x (mm)", min_value=0.0, max_value=float(lx * 1000), value=float(lx * 0.75 * 1000), step=1.0)
    obs_y_mm = st.number_input("監測點 y (mm)", min_value=0.0, max_value=float(ly * 1000), value=float(ly * 0.75 * 1000), step=1.0)

    st.header("6. 共用溫度色階")
    st.caption("所有材料共用同一組色階，方便直接比較。預設 20～45°C；進行比較時請保持上下限相同。")
    color_min_c = st.number_input(
        "色階最低溫度 (°C)", min_value=-1000.0, max_value=5000.0,
        value=20.0, step=1.0, key="color_min_c"
    )
    color_max_c = st.number_input(
        "色階最高溫度 (°C)", min_value=-1000.0, max_value=5000.0,
        value=45.0, step=1.0, key="color_max_c"
    )

    st.divider()
    st.caption(f"目前已選取 {len(st.session_state['heaters'])} 個熱源。")
    clear_all_clicked = st.button(
        "清除全部熱源", width="stretch",
        disabled=len(st.session_state["heaters"]) == 0,
    )
    run_clicked = st.button(
        "開始模擬", type="primary", width="stretch",
        disabled=len(st.session_state["heaters"]) == 0,
    )

# If the material geometry changes, existing heater coordinates may no longer
# refer to the same cells. Clear them to avoid silently moving old heat sources.
geometry_signature = (
    shape, float(lx), float(ly), int(grid_n),
    circle_radius, l_leg_width, ring_inner_radius, ring_outer_radius,
)
old_geometry_signature = st.session_state.get("_geometry_signature")
if old_geometry_signature is not None and old_geometry_signature != geometry_signature:
    st.session_state["heaters"] = []
    st.session_state["simulation_payload"] = None
    st.session_state["picker_generation"] += 1
    st.session_state["last_added_message"] = "材料形狀或網格設定已改變，為避免熱源位置錯置，原有熱源已清除。請重新點選。"
    st.session_state.pop("heater_remove_index", None)
    st.session_state["_geometry_signature"] = geometry_signature
    st.rerun()
st.session_state["_geometry_signature"] = geometry_signature

if clear_all_clicked:
    st.session_state["heaters"] = []
    st.session_state["simulation_payload"] = None
    st.session_state["picker_generation"] += 1
    st.rerun()

# Main-page mouse-based heater placement. Keep the title and instructions
# outside the Plotly figure so the chart itself stays compact and aligned.
with st.container(border=True):
    st.subheader("用滑鼠選擇熱源位置")
    guide_col, status_col = st.columns([3, 1])
    with guide_col:
        st.caption(
            "點擊材料上的方格即可新增熱源。新增前請先在左側設定功率、半徑及作用時間；"
            "每次點擊會新增一個熱源。"
        )
    with status_col:
        st.metric("已新增熱源", f"{len(st.session_state['heaters'])} 個")

    st.caption("圖例：灰藍色方格＝材料網格；彩色 ×＝熱源中心；同色虛線圓＝該熱源的作用範圍。")
    picker_fig, valid_rows, valid_cols = _geometry_picker_figure(
        preview_grid, st.session_state["heaters"]
    )
    picker_key = f"heater_picker_{st.session_state['picker_generation']}"
    selection_event = st.plotly_chart(
        picker_fig,
        key=picker_key,
        on_select="rerun",
        selection_mode="points",
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False, "responsive": True},
    )

# Plotly selection payloads differ slightly between Streamlit/Plotly versions.
# Normalize dict/list customdata and fall back to point index or x/y coordinates.
try:
    selected_points = selection_event.selection.points
except (AttributeError, KeyError, TypeError):
    selected_points = []

selected_cell = selection_points_to_cell(
    selected_points,
    valid_rows=valid_rows,
    valid_cols=valid_cols,
    grid=preview_grid,
)

if selected_cell is not None:
    try:
        row, col = selected_cell
        _save_heater_at_cell(
            preview_grid, row, col, heater_power,
            heater_radius_mm / 1000.0, heater_start, heater_stop, thickness
        )
        st.rerun()
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        st.error(f"無法新增熱源：{exc}")

# Coordinate fallback is intentionally tucked away. It provides a reliable
# alternative if a browser or Plotly frontend does not deliver a click selection.
with st.expander("滑鼠點選沒有反應？使用座標新增（備用方式）"):
    material_rows, material_cols = np.where(preview_grid.mask)
    mid = len(material_rows) // 2
    default_row = int(material_rows[mid])
    default_col = int(material_cols[mid])
    fallback_col1, fallback_col2 = st.columns(2)
    with fallback_col1:
        manual_x_mm = st.number_input(
            "熱源中心 X (mm)", min_value=0.0, max_value=float(lx * 1000.0),
            value=float(preview_grid.X[default_row, default_col] * 1000.0),
            step=1.0, key=f"manual_heater_x_mm_{st.session_state['picker_generation']}"
        )
    with fallback_col2:
        manual_y_mm = st.number_input(
            "熱源中心 Y (mm)", min_value=0.0, max_value=float(ly * 1000.0),
            value=float(preview_grid.Y[default_row, default_col] * 1000.0),
            step=1.0, key=f"manual_heater_y_mm_{st.session_state['picker_generation']}"
        )
    if st.button("以座標新增熱源", key="add_heater_by_coordinates"):
        x_m, y_m = manual_x_mm / 1000.0, manual_y_mm / 1000.0
        if not is_point_inside_material(preview_grid, x_m, y_m):
            st.error("輸入座標不在材料內，請重新選擇。")
        else:
            row, col = nearest_material_cell(preview_grid, x_m, y_m)
            try:
                _save_heater_at_cell(
                    preview_grid, row, col, heater_power,
                    heater_radius_mm / 1000.0, heater_start, heater_stop, thickness
                )
                st.rerun()
            except (ValueError, IndexError, KeyError, TypeError) as exc:
                st.error(f"無法新增熱源：{exc}")

last_added_message = st.session_state.pop("last_added_message", None)
if last_added_message:
    st.success(last_added_message)

heaters: list[Heater] = st.session_state["heaters"]
st.subheader(f"目前熱源列表（{len(heaters)} 個）")
if heaters:
    heater_table = pd.DataFrame([
        {
            "熱源": f"熱源 {i + 1}",
            "X 座標 (mm)": round(source.x * 1000.0, 2),
            "Y 座標 (mm)": round(source.y * 1000.0, 2),
            "功率 (W)": source.power_w,
            "半徑 (mm)": round(source.radius * 1000.0, 2),
            "開始 (s)": source.start_s,
            "停止 (s)": source.stop_s,
        }
        for i, source in enumerate(heaters)
    ])
    st.dataframe(heater_table, hide_index=True, width="stretch")
    remove_options = list(range(len(heaters)))
    remove_index = st.selectbox(
        "選擇要移除的熱源",
        options=remove_options,
        format_func=lambda i: f"熱源 {i + 1}（{heaters[i].x * 1000:.1f}, {heaters[i].y * 1000:.1f} mm）",
        key=f"heater_remove_index_{st.session_state['picker_generation']}",
    )
    if st.button("移除選取熱源", key="remove_selected_heater"):
        st.session_state["heaters"].pop(remove_index)
        st.session_state["simulation_payload"] = None
        st.session_state["picker_generation"] += 1
        st.rerun()
else:
    st.info("目前還沒有熱源。請先在上方材料圖上點擊任一個材料方格。")

# Run the simulation only after the user explicitly clicks the button.
if run_clicked:
    try:
        grid = build_geometry(
            shape, lx, ly, grid_n, grid_n,
            circle_radius=circle_radius,
            l_leg_width=l_leg_width,
            ring_inner_radius=ring_inner_radius,
            ring_outer_radius=ring_outer_radius,
        )
        active_heaters = tuple(st.session_state["heaters"])
        with st.spinner("正在計算溫度分布……"):
            result = simulate_heat_transfer(
                grid,
                k=k, rho=rho, cp=cp,
                thickness=thickness,
                initial_temp_c=initial_temp,
                total_time_s=total_time,
                heater=active_heaters,
                boundary_type=boundary_type,
                boundary_temp_c=boundary_temp,
                ambient_temp_c=ambient_temp,
                h_conv=h_conv,
                observation_x=obs_x_mm / 1000.0,
                observation_y=obs_y_mm / 1000.0,
            )
        st.session_state["simulation_payload"] = {
            "grid": grid,
            "heaters": active_heaters,
            "result": result,
            "settings": {
                "shape": shape, "material": material_name, "k": k, "rho": rho, "cp": cp,
                "thickness_mm": thickness_mm, "boundary": boundary_type,
                "initial_temp": initial_temp, "total_time": total_time,
            },
        }
    except Exception as exc:
        st.error(f"模擬無法完成：{exc}")

payload = st.session_state.get("simulation_payload")
if payload is None:
    st.subheader("使用方式")
    st.markdown(
        "1. 在左側設定材料形狀、材料性質與下一個熱源的參數。\n"
        "2. 在上方材料圖中點擊網格中心，新增第一個或更多熱源。\n"
        "3. 可更改左側的功率、半徑和時間，再點擊其他位置，建立不同設定的熱源。\n"
        "4. 確認熱源列表後，按左側「開始模擬」。\n"
        "5. 觀察溫度分布動畫、監測點溫度曲線及統計結果。"
    )
    st.caption("每個熱源的總功率會分配到其覆蓋的材料網格；若不同熱源重疊，重疊網格會累加各熱源的功率。")
else:
    grid = payload["grid"]
    active_heaters = payload["heaters"]
    result = payload["result"]
    settings = payload["settings"]

    st.subheader("模擬結果")
    st.caption(
        f"形狀：{settings['shape']}｜材料：{settings['material']}｜邊界：{settings['boundary']}｜"
        f"熱源數量：{len(active_heaters)}｜計算步數：{result.steps:,}｜"
        f"實際時間步長：{result.dt:.4g} s"
    )
    if color_min_c >= color_max_c:
        st.error("色階最低溫度必須小於色階最高溫度，請調整左側設定。")
    else:
        st.plotly_chart(
            temperature_animation(
                grid, result, active_heaters,
                color_min_c=color_min_c,
                color_max_c=color_max_c,
            ),
            width="stretch",
        )
        finite_temperatures = result.temperature_history[np.isfinite(result.temperature_history)]
        actual_min = float(np.min(finite_temperatures))
        actual_max = float(np.max(finite_temperatures))
        if actual_min < color_min_c or actual_max > color_max_c:
            st.warning(
                f"本次溫度範圍約為 {actual_min:.2f}～{actual_max:.2f} °C，"
                f"超出共用色階 {color_min_c:.2f}～{color_max_c:.2f} °C 的部分會以色階端點顏色顯示；"
                "實際計算數值不會被改變。若需要看出超出範圍的差異，請調整共用色階。"
            )

    stats = final_statistics(grid, result)
    cols = st.columns(3)
    for col, (label, value) in zip(cols, stats.items()):
        col.metric(label, f"{value:.2f} °C")

    st.plotly_chart(temperature_curve(result), width="stretch")
    obs_row, obs_col = result.observation_index
    st.caption(
        f"監測點實際對應的網格中心：x = {grid.x[obs_col] * 1000:.1f} mm，"
        f"y = {grid.y[obs_row] * 1000:.1f} mm。若輸入位置在材料外，曲線會取最近的材料網格。"
    )

    st.subheader("各熱源與數值穩定性資訊")
    st.write(
        f"共有 {len(result.heaters)} 個熱源；所有熱源覆蓋的材料網格聯集為 "
        f"{result.source_cell_count} 格；合計輸入功率為 "
        f"{sum(source.power_w for source in result.heaters):.3g} W。"
    )
    source_detail = pd.DataFrame([
        {
            "熱源": f"熱源 {i + 1}",
            "覆蓋網格數": result.source_counts[i],
            "總功率 (W)": source.power_w,
            "體積熱源強度 (W/m³)": result.source_q_values[i],
            "啟動時間 (s)": source.start_s,
            "停止時間 (s)": source.stop_s,
        }
        for i, source in enumerate(result.heaters)
    ])
    st.dataframe(source_detail, hide_index=True, width="stretch")
    st.write(
        f"穩定性估計上限約為 {result.stability_limit:.4g} s；"
        f"本次使用時間步長 {result.dt:.4g} s。"
    )
    if result.steps >= 100_000:
        st.warning("本次計算步數較多，建議降低網格解析度或縮短模擬時間。")

    st.subheader("匯出資料")
    field_csv = final_field_dataframe(grid, result).to_csv(index=False).encode("utf-8-sig")
    curve_csv = observation_dataframe(result).to_csv(index=False).encode("utf-8-sig")
    c1, c2 = st.columns(2)
    c1.download_button("下載最終溫度場 CSV", data=field_csv, file_name="final_temperature_field.csv", mime="text/csv")
    c2.download_button("下載監測點溫度曲線 CSV", data=curve_csv, file_name="temperature_time_curve.csv", mime="text/csv")

    with st.expander("模型假設與初版限制"):
        st.markdown(
            "- 假設材料均勻、各向同性，且 k、ρ、cp 不隨溫度改變。\n"
            "- 使用二維平面模型，厚度方向溫度視為均勻；每個熱源的總功率會分配到其覆蓋的材料網格。\n"
            "- 多個熱源可有不同位置、功率、半徑及作用時間；重疊區域會將各熱源功率相加。\n"
            "- 圓形與環形邊界使用方形網格近似，會有階梯狀邊界誤差。\n"
            "- 邊界條件是簡化模型；對流只以表面散熱係數表示，不求解周圍流體。\n"
            "- 滑鼠只能選擇材料網格中心；位置精度受網格解析度限制。\n"
            "- 材料參數為常見近似值，實際數值會隨合金種類、溫度及資料來源改變。"
        )
