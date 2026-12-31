# 二維熱傳導模擬器(可自訂形狀與多熱源位置)

**版本：v1.2.4**  
**專題類型：Python／工程物理數值模擬／互動式網頁應用**

本專題以 Python 建立二維熱傳導模擬器。使用者可以選擇材料形狀與材料參數，在網格圖上用滑鼠選取一個或多個熱源位置，設定各熱源的功率、半徑與作用時間，再觀察溫度場隨時間的變化。程式以顯式保守有限體積法（Finite Volume Method, FVM）計算網格間的熱量交換，並透過 Streamlit 和 Plotly 呈現互動介面與結果。

> **模型定位：** 本程式是用來學習及比較熱傳導趨勢的二維簡化數值模型，不是經過完整工程認證的產品設計工具。使用時應同時閱讀本文件的模型假設與限制。

## 1. 專題目的與要解決的問題

熱傳導會受到材料物性、材料幾何形狀、熱源位置與功率、加熱時間及邊界條件影響。本專題希望把這些條件轉換成可調整的程式參數，讓使用者透過互動模擬觀察：

1. 同樣的熱源條件下，不同材料的溫度分布有何差異？
2. 熱源位於材料中央、邊緣或不同位置時，溫度場如何改變？
3. 多個熱源同時或分時啟動時，熱源附近及重疊區域的溫度如何變化？
4. 材料形狀與邊界條件改變時，熱量傳遞路徑有何不同？

本程式目前支援正方形、長方形、圓形、L 形及環形的二維材料區域；使用者可以透過滑鼠點選網格中心新增多個熱源，也可以使用座標輸入作為備用方式。

## 2. 主要功能

- **材料形狀：** 正方形、圓形、L 形及環形。
- **材料參數：** 內建銅、鋁、不鏽鋼（近似）參數，亦可自行輸入熱傳導係數、密度與比熱容。
- **熱源位置：** 在材料網格圖上點選網格中心新增熱源；另提供座標輸入備用方式。
- **多熱源：** 每個熱源可設定自己的總功率、作用半徑、開始時間及停止時間；可以新增、移除或清除熱源。
- **邊界條件：** 絕熱、對流及固定溫度。
- **模擬結果：** 二維溫度分布動畫、指定監測位置的溫度—時間曲線，以及最高、最低、平均溫度。
- **共用色階：** 溫度動畫使用固定的色階上下限，預設為 20～45°C；比較不同材料時應使用同一組上下限。
- **資料匯出：** 可下載最終溫度場及監測點溫度曲線 CSV。
- **數值資訊：** 顯示計算步數、實際時間步長、穩定性估計上限及各熱源分配資訊。

## 3. 主要物理原理與數值方法

### 3.1 模型假設

目前模型採用下列假設：

1. 材料均勻且各向同性。
2. 熱傳導係數 `k`、密度 `rho` 及比熱容 `cp` 在一次模擬中視為常數，不隨溫度改變。
3. 使用二維平面模型，假設厚度方向的溫度均勻；材料厚度以 `thickness` 表示，計算控制體積及傳熱面積時會使用此厚度。
4. 只計算固體內部熱傳導，以及所選的簡化邊界熱交換；不求解周遭流體流場，也不計算熱輻射。
5. 一次模擬使用一種均質材料。程式可以分別比較銅、鋁與不鏽鋼，但**目前不代表已經支援同一塊板內銅、鋁混合的複合材料界面**。
6. 幾何形狀以 cell-centred Cartesian grid（以網格中心代表控制體積）及布林遮罩近似；圓形、環形的曲線邊界會呈現階梯狀。

### 3.2 熱傳導控制方程式

對均勻、各向同性且物性為常數的材料，含體積熱源的二維瞬態熱傳導方程式為：

$$
\rho c_p\frac{\partial T}{\partial t}
= k\left(\frac{\partial^2T}{\partial x^2}+\frac{\partial^2T}{\partial y^2}\right)+Q_v
$$

其中：

| 符號 | 意義 | 單位 |
|---|---|---|
| `T` | 溫度 | °C 或 K（溫差數值相同） |
| `t` | 時間 | s |
| `x, y` | 平面座標 | m |
| `k` | 熱傳導係數 | W/(m·K) |
| `rho`（$`\rho`$） | 密度 | kg/m³ |
| `cp`（$`c_p`$） | 比熱容 | J/(kg·K) |
| `Q_v` | 體積熱源強度 | W/m³ |

熱擴散率定義為：

$$
\alpha=\frac{k}{\rho c_p}
$$

其單位為 m²/s。`materials.py` 提供 `thermal_diffusivity()` 作為參數分析輔助函式；目前 `heat_solver.py` 的主要計算則直接使用網格熱容量及網格面熱導度，並非先計算 `alpha` 再套用 FDM 更新式。

### 3.3 為什麼使用有限體積法（FVM）

本專題目前採用**顯式保守有限體積法**。作法是把材料切分成許多小控制體積，對每個控制體積建立能量平衡：網格內能量的改變，等於各網格面熱流的淨和，再加上體積熱源與邊界熱交換。

單一網格的熱容量為：

$$
C_i=\rho c_p V_i=\rho c_p\,\Delta x\,\Delta y\,b
$$

其中 `b` 是材料厚度，`V_i` 是單一網格控制體積；`C_i` 的單位為 J/K。

兩個相鄰網格之間的熱導度為：

$$
G_x=\frac{k\,\Delta y\,b}{\Delta x},\qquad
G_y=\frac{k\,\Delta x\,b}{\Delta y}
$$

`G` 的單位為 W/K。若相鄰網格 `i` 與 `j` 的溫度分別為 $T_i$ 與 $T_j$，由 `j` 傳入 `i` 的熱功率可寫為：

$$
\dot Q_{i\leftarrow j}=G_{ij}(T_j-T_i)
$$

對同一個內部網格面，程式會對兩側網格分別加上正、負相反的熱功率。因此，內部網格間的熱交換在離散計算中成對抵銷，符合內部能量交換的守恆概念。

### 3.4 多熱源的功率分配

每個熱源由 `Heater` 物件表示，包含中心座標 $(x_h,y_h)$、總功率 $P$、作用半徑 $R$、開始時間及停止時間。程式以圓形範圍判斷熱源覆蓋哪些材料網格中心：

$$
(x-x_h)^2+(y-y_h)^2\leq R^2
$$

只有同時位於材料遮罩內、且網格中心落在熱源圓形範圍內的網格，才會納入該熱源的受熱區。若某熱源覆蓋 `N` 個網格，則受熱體積為：

$$
V_{\rm heated}=N\,\Delta x\,\Delta y\,b
$$

該熱源的體積熱源強度為：

$$
Q_v=\frac{P}{V_{\rm heated}}
$$

程式將單一熱源的總功率平均分配給受熱網格：

$$
P_{i,m}=\begin{cases}
P_m/N_m,&\text{網格 }i\text{ 位於熱源 }m\text{ 的有效作用區}\\
0,&\text{其他情況}
\end{cases}
$$

若多個熱源重疊，該網格收到的熱源功率為各個啟動中熱源的功率總和：

$$
P_{i,\rm source}(t)=\sum_m P_{i,m}\,I_m(t)
$$

其中 $I_m(t)$ 在熱源 `m` 的設定啟動時間區間內為 1，其他時間為 0。程式以每個時間步的中點判斷熱源是否啟動。每個熱源的網格功率總和會等於該熱源輸入的總功率（浮點數誤差除外）。

### 3.5 邊界條件

本程式有三種邊界設定：

**(1) 絕熱邊界**

$$
\dot Q_{\rm boundary}=0
$$

表示材料外露面沒有熱量進出。

**(2) 對流邊界**

目前以簡化的邊界熱導度 $G_b=hA$ 計算：

$$
\dot Q_b=hA(T_\infty-T_i)
$$

其中 `h` 為對流熱傳係數（W/(m²·K)）、`A` 為外露面積、$T_\infty$ 為環境溫度、$T_i$ 為邊界網格溫度。此為簡化邊界模型，沒有另外串聯計算網格中心至表面的固體半格導熱熱阻，也沒有求解外部流場。

**(3) 固定溫度邊界**

將指定邊界溫度視為位於邊界面，邊界面距離網格中心約半個網格。以 x 方向外露面為例：

$$
G_{b,x}=\frac{2kA_x}{\Delta x}
$$

邊界交換功率為：

$$
\dot Q_b=G_b(T_b-T_i)
$$

y 方向則將 $\Delta x$ 換成 $\Delta y$，面積也依方向調整。

### 3.6 顯式時間更新與穩定性

對每個材料網格，將內部網格面熱流、邊界熱交換與熱源功率加總成淨功率 $P_{i,\rm net}$，再用顯式時間推進：

$$
T_i^{n+1}=T_i^n+\frac{\Delta t}{C_i}P_{i,\rm net}^{n}
$$

這是 `heat_solver.py` 中更新溫度的主要公式。程式先計算每個網格相連的總熱導度 $G_{i,\rm sum}$，並估算：

$$
\Delta t_{\rm limit}=\frac{1}{\displaystyle\max_i\left(G_{i,\rm sum}/C_i\right)}
$$

實際選用時間步長時，再乘上安全係數（程式預設 0.45），並調整計算步數，使模擬時間能剛好到達使用者設定的總時間。程式另設最大計算步數上限，避免不合理的設定造成過長運算。這是本離散網格模型的顯式時間步長限制估計，不應視為所有熱傳導模型通用的公式。

## 4. 材料參數

目前 `materials.py` 的內建示範值如下。數值以常見室溫物性作近似，並非所有純度、合金牌號、熱處理狀態及溫度下都相同。

| 程式中的材料名稱 | `k` W/(m·K) | `rho` kg/m³ | `cp` J/(kg·K) |
|---|---:|---:|---:|
| 銅 | 401 | 8,960 | 385 |
| 鋁 | 237 | 2,700 | 900 |
| 不鏽鋼（近似） | 16 | 8,000 | 500 |

其中不鏽鋼的數值為示範用近似設定，並未在程式中指定特定鋼種。若報告要將它稱為 AISI 304 或 316，應先依實際牌號更新並引用對應資料，不能只因數值接近就推定牌號。

## 5. 安裝與使用方式

### 5.1 執行環境

- 建議 Python 3.10 或更新版本。
- 作業系統：Windows、macOS 或 Linux（需能安裝相依套件）。
- 網頁介面使用 Streamlit；圖表使用 Plotly。

### 5.2 安裝套件

在終端機切換到包含 `main.py` 與 `requirements.txt` 的專題資料夾：

```bash
python -m pip install -r requirements.txt
```

若要執行自動測試，另安裝 pytest：

```bash
python -m pip install pytest
```

### 5.3 啟動網頁

```bash
python -m streamlit run main.py
```

啟動後，在瀏覽器開啟終端機顯示的 Local URL，通常為 `http://localhost:8501`。停止伺服器可在終端機按 `Ctrl + C`。

### 5.4 操作流程

1. 在左側選擇材料形狀、尺寸及網格解析度。
2. 選擇銅、鋁、不鏽鋼（近似），或輸入自訂材料參數。
3. 設定厚度、初始溫度及下一個熱源的功率、半徑與開始／停止時間。
4. 在主畫面的材料網格圖上點擊一個材料網格中心，新增熱源。
5. 若要設定另一個熱源，先更改左側熱源參數，再點擊另一個位置。可重複此步驟建立多個熱源。
6. 在熱源列表檢查座標與參數；必要時移除某個熱源或清除全部熱源。
7. 選擇邊界條件與監測座標，按下「開始模擬」。
8. 播放溫度場動畫，查看監測點溫度曲線、統計資料及時間步長資訊。
9. 下載最終溫度場 CSV 或監測點溫度曲線 CSV。

**選點限制：** 滑鼠點選的是材料網格中心，而非任意連續座標；可選位置的精細程度由網格解析度決定。若材料形狀、尺寸或網格解析度改變，為避免舊熱源對應錯誤位置，程式會清除既有熱源。若瀏覽器沒有回傳選取事件，可展開「滑鼠點選沒有反應？使用座標新增（備用方式）」。

### 5.5 共用色階

溫度動畫預設使用 20～45°C 的固定色階。比較不同材料或不同熱源配置時，請保持色階上下限一致，並保持其他比較條件一致。超出色階範圍的溫度只會在圖上以端點顏色顯示；原始計算結果及 CSV 數值不會被截斷。

## 6. 程式架構與理論對應

| 檔案 | 主要函式／類別 | 程式工作 | 對應原理或技術 |
|---|---|---|---|
| `main.py` | Streamlit 頁面、`_save_heater_at_cell()`、`_geometry_picker_figure()` | 讀取設定、管理熱源、啟動模擬及展示結果 | 使用者輸入、程式流程控制、Session State |
| `selection.py` | `selection_points_to_cell()` | 將 Plotly 滑鼠事件轉成網格索引 | 圖表事件資料解析、座標對應 |
| `geometry.py` | `GeometryGrid`、`build_geometry()` | 建立 cell-centred 網格與材料遮罩 | 幾何方程式、網格離散化 |
| `materials.py` | `MATERIALS`、`get_material()`、`thermal_diffusivity()` | 儲存及取得材料物性 | 熱傳導係數、密度、比熱、熱擴散率 |
| `heaters.py` | `Heater`、`build_heater_power_map()` | 建立熱源並把總功率分配到受熱網格 | 圓形作用區、體積熱源、功率守恆 |
| `boundary.py` | `exposed_faces()`、`boundary_conductance_per_face()` | 找出材料外露面並建立邊界熱導度 | 絕熱、對流、固定溫度邊界 |
| `heat_solver.py` | `SimulationResult`、`simulate_heat_transfer()` | 計算網格熱流、邊界交換、熱源及時間推進 | 顯式保守有限體積法、能量平衡、穩定性估計 |
| `visualization.py` | `temperature_animation()`、`temperature_curve()` | 顯示溫度場動畫與監測點曲線 | Plotly Heatmap、動畫、折線圖及固定色階 |
| `analysis.py` | `final_statistics()`、`final_field_dataframe()`、`observation_dataframe()` | 統計溫度並整理 CSV 資料 | NumPy 統計、Pandas DataFrame |
| `tests/` | 幾何、選點、求解器、視覺化測試 | 檢查主要功能與數值行為 | 自動化測試與基本驗證 |

## 7. 執行成果展示

 - 主頁面以及操作設定
<img width="1280" height="800" alt="01-home-and-settings" src="https://github.com/user-attachments/assets/05a59dbd-5717-4857-a8cc-022a60394095" />

 - 滑鼠點擊新增熱源位置
<img width="1280" height="798" alt="02-mouse-multiple-heaters png" src="https://github.com/user-attachments/assets/c5a96249-1975-46eb-9f02-ff7afd2f2e04" />

 - 2D熱量傳遞溫度模擬之動畫
<img width="1026" height="530" alt="03-temperature-animation" src="https://github.com/user-attachments/assets/544efa81-fbaa-4dfb-b37c-0305cc4cf3a3" />

 - 溫度曲線及狀態圖
<img width="995" height="586" alt="04-temperature-curve-and-statistics" src="https://github.com/user-attachments/assets/52deee7e-5ec4-4393-880a-ad499be98b3c" />


## 8. 測試與驗證

在專題根目錄執行：

```bash
python -m pytest -q
```

目前附帶的測試涵蓋：

- 五種幾何形狀可建立有效材料網格。
- Plotly 選取資料為清單、字典及座標備援時，能轉成正確網格索引；材料外的選取會被拒絕。
- 單一熱源的網格功率加總等於輸入功率。
- 絕熱且沒有有效熱源時，均勻初始溫度維持不變。
- 局部熱源能使附近材料網格升溫。
- 多個熱源的功率可相加，重疊區域也能累加。
- 動畫各影格使用固定共用色階，並顯示多個熱源位置。

本次文件整理時，在目前執行環境執行 `python -m pytest -q` 的結果為 **15 passed**。這是自動化測試結果，不等同於已在所有瀏覽器／電腦上完成完整介面測試。請在自己的電腦重新啟動網頁，確認滑鼠選點、動畫播放及 CSV 下載，並在 README 加入實際截圖。

## 9. 模型限制與未來改進

1. 幾何邊界以笛卡兒方形網格的中心點判斷，曲線邊界為階梯狀近似；網格解析度會影響幾何精度。
2. 熱源作用區也是以網格中心判斷；受熱網格採整格納入，沒有做部分網格面積／體積比例積分。
3. 熱源在其作用範圍內平均分配總功率，尚未支援高斯分布或其他非均勻熱源分布。
4. 滑鼠選點只能選擇網格中心；不能在目前版本中直接拖曳或任意繪製熱源形狀。
5. 一次模擬假設單一均質材料；尚未完成不同材料交界面的接觸熱阻或複合材料求解。
6. 對流邊界使用簡化的 `hA` 邊界熱導度，沒有將固體內部半格導熱熱阻與對流熱阻串聯，也沒有求解外部流場。
7. 不包含熱輻射、相變、溫度相依物性及厚度方向溫度變化。
8. 目前測試是功能及基本數值合理性測試；尚未建立完整的解析解比較、網格收斂研究或實驗量測驗證。
9. 材料參數為近似示範數值；若作為工程設計依據，需換成明確牌號、溫度條件及可信來源的資料，並進行更完整驗證。

可延伸方向包括：部分網格覆蓋比例、不同材料區域與介面熱阻、非均勻熱源、網格收斂分析、解析解驗證，以及更精確的對流邊界模型。

## 10. 參考資料

1. Idaho National Laboratory, **TMAP8 – Heat Transfer Module: Basic Theory of Heat Transfer**，熱傳導方程式、體積熱源與邊界條件概念。https://tmap8.inl.gov/modules/heat_transfer/index.html
2. Ibrahim Sezai, Eastern Mediterranean University, **Chapter 8: Finite Volume Method for Unsteady Flows**，控制體積積分、非穩態熱傳導及有限體積離散概念。https://opencourses.emu.edu.tr/file.php/27/Chapter_8.pdf
3. National Institute of Standards and Technology (NIST), **Database for Solder Properties with Emphasis on New Lead-free Solders**, Table 2.2.5，金屬元素熱物性參考表（含鋁、銅的密度、比熱及熱傳導係數）。https://www.metallurgy.nist.gov/solder/NIST_LeadfreeSolder_v4.pdf
4. British Stainless Steel Association, **Ambient temperature physical properties of stainless steels to BS EN 10088-1**，不鏽鋼不同類別的室溫物性資料。https://bssa.org.uk/bssa_articles/ambient-temperature-physical-properties-of-stainless-steels-to-bs-en-10088-1/
5. Streamlit Documentation, **st.plotly_chart**，互動式 Plotly 圖表及點選事件 API。https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart
6. Plotly Python Documentation，Scatter、Heatmap、動畫與圖表格式說明。https://plotly.com/python/
7. NumPy Documentation，陣列、布林遮罩及數值運算。https://numpy.org/doc/
8. pandas Documentation，DataFrame 與 CSV 資料處理。https://pandas.pydata.org/docs/
9. eFunda, **General Information on Element Copper**，銅的密度、比熱容及熱傳導係數參考值。https://www.efunda.com/materials/elements/element_info.cfm?Element_ID=Cu

**程式來源聲明：** 本專題沒有直接複製某個第三方 GitHub 熱傳導專案作為完整程式。開發過程使用 ChatGPT 協助規劃架構、產生程式草稿、解釋公式及除錯；實際使用的 Python 套件 API 與物理模型參考上列官方文件及理論資料。AI 協助範圍與驗證方式另見 `AI_USAGE.md`。
