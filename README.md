# EOS-ThermoLab：真實氣體熱力學性質與氣液相平衡數值模擬分析系統

以 Python 實作理想氣體、Van der Waals (vdW) 與 Peng-Robinson (PR) 狀態方程式，自動求解壓縮因子、判定穩定相、用 Maxwell 等面積法計算飽和蒸氣壓，並與實驗數據比對。

![CO2 的 P-V 等溫線與氣液共存區](docs/images/CO2_PR_PV.png)

## 1. 程式功能與目的

### 要解決的問題

理想氣體方程式 PV = nRT 忽略分子體積與分子間引力，只適用於低壓高溫。超臨界 CO₂ 萃取、天然氣儲運這類高壓或近臨界的系統，用它估算體積會有明顯誤差（4.3 節的測試點平均約三成）。改用真實氣體狀態方程式又會遇到兩個手算困難：

1. 方程式是體積的**三次非線性方程式**，一組 (T, P) 可能有三個根，要判斷哪一個才是真實狀態。
2. 低於臨界溫度時等溫線出現 **S 型迴圈**，必須用等面積條件才能求出飽和蒸氣壓。

### 主要功能

| 功能 | 說明 |
|---|---|
| 單點狀態計算 | 輸入 T、P，比較三種模型的 Z、V、φ、ΔH<sup>dep</sup>、ΔS<sup>dep</sup> 與穩定相 |
| 氣液相平衡 | Maxwell 等面積法求 P<sup>sat</sup>、V<sub>L</sub>、V<sub>V</sub>，並得到汽化熱 |
| 基準驗證 | CO₂、CH₄、N₂、NH₃、H₂O、O₂ 與實驗關聯式及參考方程式比較誤差 |
| 視覺化與匯出 | P-V、P-T、Z-Pr 圖（300 dpi PNG）與 CSV 數據表 |
| 應用案例 | 估算高壓鋼瓶實際能裝多少公斤氣體 |

## 2. 主要原理與理論依據

### 符號

| 符號 | 意義 | 單位 |
|---|---|---|
| T, P, V | 溫度、壓力、莫耳體積 | K, Pa, m³/mol |
| R | 氣體常數 8.314462618 | J/(mol·K) |
| T<sub>c</sub>, P<sub>c</sub>, ω | 臨界溫度、臨界壓力、離心因子 | K, Pa, 無因次 |
| T<sub>r</sub>, P<sub>r</sub> | 對比溫度 T/T<sub>c</sub>、對比壓力 P/P<sub>c</sub> | 無因次 |
| a, b | 分子間引力參數 a = a<sub>c</sub>·α(T)、分子體積參數 | Pa·m⁶/mol², m³/mol |
| α(T), κ | 引力隨溫度變化的修正函數，及其中的係數 | 無因次 |
| ε, σ, Ω<sub>a</sub>, Ω<sub>b</sub> | 各模型的常數（見 2.1 的表格） | 無因次 |
| Z | 壓縮因子 PV/(RT)，理想氣體為 1 | 無因次 |
| φ | 逸壓係數 | 無因次 |
| ΔH<sup>dep</sup>, ΔS<sup>dep</sup>, G<sup>dep</sup> | 焓、熵、Gibbs 自由能的偏差函數（見 2.3） | J/mol, J/(mol·K), J/mol |
| P<sup>sat</sup>, V<sub>L</sub>, V<sub>V</sub> | 飽和蒸氣壓、飽和液體與飽和蒸氣的莫耳體積 | Pa, m³/mol |

### 2.1 狀態方程式

vdW 與 PR 都可以寫成同一個通式：

$$P=\frac{RT}{V-b}-\frac{a_c\,\alpha(T)}{(V+\epsilon b)(V+\sigma b)},\qquad a_c=\Omega_a\frac{R^2T_c^2}{P_c},\qquad b=\Omega_b\frac{RT_c}{P_c}$$

| 模型 | ε | σ | Ω<sub>a</sub> | Ω<sub>b</sub> | α(T) |
|---|---|---|---|---|---|
| vdW | 0 | 0 | 27/64 | 1/8 | 1 |
| PR | 1 − √2 | 1 + √2 | 0.45724 | 0.07780 | [1 + κ(1 − √T<sub>r</sub>)]² |

$$\kappa=0.37464+1.54226\,\omega-0.26992\,\omega^2$$

### 2.2 壓縮因子的三次方程式

令 $A=\dfrac{aP}{R^2T^2}$ 、 $B=\dfrac{bP}{RT}$ 、 $u=\epsilon+\sigma$ 、 $w=\epsilon\sigma$ ，代入 $Z=PV/RT$ 得

$$Z^3+[(u-1)B-1]Z^2+[A+wB^2-uB-uB^2]Z-[AB+wB^2+wB^3]=0$$

**Cardano 解析法**：把上式寫成 $f(Z)=Z^3+c_2Z^2+c_1Z+c_0=0$ ，令 $Z=t-c_2/3$ 化成 $t^3+pt+q=0$ ，用判別式 $D=(q/2)^2+(p/3)^3$ 判斷根的個數。D > 0 有一個實根，D ≤ 0 有三個實根。所得的根再用 **Newton-Raphson** 修正：

$$Z_{k+1}=Z_k-\frac{f(Z_k)}{f'(Z_k)}$$

### 2.3 偏差函數與相態判定

偏差函數是「真實流體」減去「同溫同壓理想氣體」的差值。令

$$I=\frac{1}{\sigma-\epsilon}\ln\frac{Z+\sigma B}{Z+\epsilon B}\quad(\text{vdW 極限為 }I=B/Z)$$

$$\ln\phi=Z-1-\ln(Z-B)-\frac{A}{B}I$$

$$\frac{\Delta H^{dep}}{RT}=Z-1+\left(\frac{d\ln\alpha}{d\ln T}-1\right)\frac{A}{B}I,\qquad \frac{\Delta S^{dep}}{R}=\ln(Z-B)+\frac{d\ln\alpha}{d\ln T}\cdot\frac{A}{B}I$$

因為 $G^{dep}=RT\ln\phi$ ，同溫同壓下 **φ 最小的根就是 Gibbs 自由能最低的穩定相**。

### 2.4 Maxwell 等面積法

T < T<sub>c</sub> 時，兩相平衡壓力 P<sup>sat</sup> 滿足

$$F(P)=\int_{V_L}^{V_V}P_{EOS}(V)\,dV-P\,(V_V-V_L)=0$$

由於 $dF/dP=-(V_V-V_L)<0$ ，F 單調遞減，只有一個解，適合用二分法。步驟如下：

1. 求旋節點（spinodal， $\partial P/\partial V=0$ ），它們的壓力就是 P<sup>sat</sup> 的上下界。
2. 在每個試探壓力 P 解三次方程式，最小根為 V<sub>L</sub>、最大根為 V<sub>V</sub>。
3. 令 $V=e^u$ ，以**合成 Simpson 1/3 法**計算 $\int PV\,du$ 。
4. 用二分法更新 P，直到 F(P) = 0。

Simpson 1/3 法為 $\int_a^b f\,dx\approx\frac{h}{3}\left[f_0+4\sum f_{odd}+2\sum f_{even}+f_n\right]$ 。

解出後，汽化熱為 $\Delta H_{vap}=\Delta H^{dep}_V-\Delta H^{dep}_L$ ，並以獨立的等逸壓條件 $\phi_L=\phi_V$ 檢查答案。

### 2.5 實驗蒸氣壓

Antoine 方程式（NIST WebBook 格式）： $\log_{10}(P/\text{bar})=A-\dfrac{B}{T/\text{K}+C}$ 。CO₂ 改用 Span & Wagner (1996) 的蒸氣壓方程式，原因見 [DEVELOPMENT.md](DEVELOPMENT.md)。

## 3. 安裝與使用方式

**環境**：Python 3.10 以上，Windows、macOS、Linux 皆可。必要套件只有 `numpy` 與 `matplotlib`。

```bash
git clone https://github.com/tingzun/EOS-ThermoLab.git
cd EOS-ThermoLab
python -m pip install -r requirements.txt
```

沒有安裝 git 時，可在 GitHub 頁面按 Code → Download ZIP，解壓縮後在該資料夾執行最後一行。macOS 若找不到 `python`，請改用 `python3`。

**互動選單**（建議）：

```bash
python main.py
```

**命令列模式**：

```bash
python main.py state CO2 -T 280 -P 30           # 單點計算：T 為 K，P 為 bar
python main.py sat CO2 --tmin 220 --tmax 300 -n 9   # 飽和性質表 + CSV
python main.py benchmark                        # 六種流體驗證
python main.py plot CO2 --kind all --show       # 三種圖並開啟視窗
python main.py plot CO2 --kind pv --model vdW   # 改用 vdW 模型
python main.py tank CH4 -T 298.15 -P 200 -V 50  # 50 L 鋼瓶
```

流體代號為 `CO2`、`CH4`、`N2`、`NH3`、`H2O`、`O2`。輸出存於 `results/`，可在子指令前加上 `--out 資料夾` 更改。

**執行測試**：

```bash
python -m pip install pytest
python -m pytest
```

## 4. 執行成果展示

以下都是程式的實際輸出。

### 4.1 單點狀態：CO₂ 在 280 K、30 bar

```text
二氧化碳 CO2：T = 280 K, P = 30 bar（Tr = 0.921, Pr = 0.407）

模型   穩定相    Z        V (cm³/mol)  φ        ΔHdep (kJ/mol)  ΔSdep (J/mol·K)  所有 Z 根
-----  --------  -------  -----------  -------  --------------  ---------------  -------------------------
Ideal  理想氣體  1.00000  776.017      1.00000  0.0000          0.0000           1.00000
vdW    氣相      0.82675  641.572      0.85326  -0.9733         -2.1565          0.82675
PR     氣相      0.76930  596.987      0.80907  -1.6538         -4.1450          0.06887, 0.12747, 0.76930

vdW 在此溫度的飽和蒸氣壓 Psat = 52.5542 bar
PR 在此溫度的飽和蒸氣壓 Psat = 41.5967 bar
```

PR 有三個 Z 根，程式選出 φ 最小的 0.76930（氣相）。30 bar 低於 PR 算出的飽和蒸氣壓 41.6 bar，兩種判斷一致。

### 4.2 CO₂ 飽和性質

```text
二氧化碳 CO2 飽和性質（PR + Maxwell 等面積法）

T (K)   Psat (bar)  VL (cm³/mol)  VV (cm³/mol)  ΔHvap (kJ/mol)  實驗 Psat (bar)  誤差 (%)
------  ----------  ------------  ------------  --------------  ---------------  --------
220.00  5.9588      36.18         2815.7        15.138          5.9913           -0.54
230.00  8.8554      37.53         1919.3        14.482          8.9292           -0.83
240.00  12.71       39.15         1341.5        13.735          12.825           -0.90
250.00  17.707      41.15         955.28        12.873          17.85            -0.80
260.00  24.044      43.67         688.49        11.862          24.187           -0.59
270.00  31.931      47.00         498.5         10.651          32.032           -0.32
280.00  41.597      51.68         358.88        9.147           41.607           -0.02
290.00  53.286      59.06         251.92        7.152           53.178           +0.20
300.00  67.265      74.80         161.34        3.952           67.131           +0.20
```

### 4.3 六種流體驗證

```text
飽和蒸氣壓與實驗關聯式的平均絕對誤差 (AAD)

流體  溫度範圍 (K)  點數  vdW (%)  PR (%)  實驗數據來源
----  ------------  ----  -------  ------  --------------------------------------------
CO2   218-301       12    75.8     0.49    Span & Wagner 1996
CH4   91-189        12    160.6    0.88    Prydz & Goodwin 1972
N2    63-125        12    176.8    4.28    Edejer & Thodos 1967
NH3   196-364       10    799.3    1.29    Stull 1947
H2O   275-541       8     4939.8   8.97    Bridgeman & Aldrich 1964; Liu & Lindsay 1970
O2    55-153        12    748.4    3.07    Brower & Thodos 1968

與多參數參考方程式（data/，由 CoolProp 產生）的平均絕對誤差 (%)

流體  模型   單相區 Z  Psat    VL      VV     ΔHvap
----  -----  --------  ------  ------  -----  -----
CO2   Ideal  28.68     -       -       -      -
CO2   vdW    5.81      71.87   62.62   42.23  54.66
CO2   PR     1.42      0.54    3.42    1.09   1.12
CH4   Ideal  31.08     -       -       -      -
CH4   vdW    4.95      110.57  47.03   45.80  41.17
CH4   PR     2.09      0.70    7.79    1.47   1.27
N2    Ideal  29.87     -       -       -      -
N2    vdW    4.84      127.83  46.41   48.29  43.49
N2    PR     2.21      0.79    8.46    1.73   1.39
NH3   Ideal  34.38     -       -       -      -
NH3   vdW    8.36      349.28  89.90   60.63  54.77
NH3   PR     4.60      0.63    13.96   3.74   3.16
H2O   Ideal  35.36     -       -       -      -
H2O   vdW    10.55     498.88  110.18  65.37  58.93
H2O   PR     6.95      2.03    24.33   3.43   2.94
O2    Ideal  30.55     -       -       -      -
O2    vdW    4.84      117.64  46.76   46.85  42.21
O2    PR     2.11      0.76    8.05    1.64   1.26
```

- PR 的蒸氣壓誤差遠小於 vdW。PR 的 α(T) 含有離心因子 ω，而 vdW 沒有任何可反映分子形狀的參數。
- 第一張表的 N₂ 與 H₂O 誤差偏大，一部分來自 Antoine 擬合本身。例如水的 Liu & Lindsay 參數在適用範圍兩端與參考方程式相差約 19%。第二張表改用參考方程式後，PR 的誤差分別為 0.79% 與 2.03%。
- PR 的弱點是**液相體積**，特別是 NH₃ 與 H₂O 這類有氫鍵的極性分子（V<sub>L</sub> 誤差 14% 與 24%）。
- 水在接近三相點（273 K）時，PR 的蒸氣壓會低估約 20%，不適合拿來做精密計算。

### 4.4 圖表

| P-T 飽和蒸氣壓 | Z-Pr 壓縮因子 |
|---|---|
| ![CO2 P-T](docs/images/CO2_PT.png) | ![CO2 Z](docs/images/CO2_Z.png) |
| **vdW 模型的 P-V 等溫線** | **水的 P-T 飽和蒸氣壓** |
| ![CO2 vdW](docs/images/CO2_vdW_PV.png) | ![H2O P-T](docs/images/H2O_PT.png) |

### 4.5 應用案例：天然氣鋼瓶

```text
50 L 鋼瓶裝 甲烷 CH4，T = 298.15 K, P = 200 bar

模型   狀態        Z       質量 (kg)  與 PR 的差異 (%)
-----  ----------  ------  ---------  ----------------
Ideal  理想氣體    1.0000  6.472      -19.3
vdW    超臨界流體  0.8208  7.884      -1.7
PR     超臨界流體  0.8071  8.018      +0.0
```

CoolProp 的甲烷參考方程式給出 7.855 kg。理想氣體**少估約 18%**，PR 高估約 2%。這個狀態點上 vdW 恰好更接近（高估 0.4%），但從 4.3 的整體誤差可知這不是通則。

## 5. 程式架構

```text
EOS-ThermoLab/
├── main.py                  程式進入點
├── eos_thermolab/
│   ├── numerics.py          純數學：Cardano、Newton、Simpson、二分法
│   ├── fluids.py            六種流體的物性與實驗蒸氣壓關聯式
│   ├── models.py            三種狀態方程式、偏差函數、相態判定
│   ├── equilibrium.py       旋節點搜尋與 Maxwell 等面積法
│   ├── analysis.py          驗證誤差、鋼瓶案例、CSV 匯出
│   ├── plotting.py          Matplotlib 圖表
│   └── cli.py               互動選單與命令列
├── data/                    參考方程式產生的驗證數據
├── scripts/generate_reference.py   重建 data/ 的腳本
└── tests/                   自動化測試
```

計算流程：`cli` → `analysis` / `plotting` → `equilibrium` → `models` → `numerics`

### 理論與程式的對應

| 理論 | 模組與函數 | 實作方式 |
|---|---|---|
| 2.1 狀態方程式通式 | `models.CubicEOS.pressure`、`dPdV` | 通式只寫一次，`VanDerWaals` 與 `PengRobinson` 只提供 ε、σ、Ω、α(T) |
| 2.2 三次方程式 | `models.CubicEOS.z_roots` | 由 A、B 組出係數，只保留 Z > B 的根 |
| 2.2 Cardano 與 Newton | `numerics.cardano_raw`、`newton_polish`、`solve_cubic` | Cardano 給初值，Newton 修正，再用根與係數關係求小根 |
| 2.3 偏差函數 | `ln_phi`、`h_departure`、`s_departure` | 解析式 |
| 2.3 最低 Gibbs 自由能 | `models.CubicEOS.state` | 對所有根取 ln φ 最小者 |
| 2.4 旋節點 | `equilibrium.spinodal_volumes` | 先找 dP/dV > 0 的點，再向兩側二分 |
| 2.4 Simpson 積分 | `numerics.simpson`、`equilibrium.loop_integral` | 以 u = ln V 為變數，2000 個區間 |
| 2.4 等面積條件 | `equilibrium.solve_saturation` | 對 ln P 二分 |
| 2.5 實驗蒸氣壓 | `fluids.Antoine`、`SpanWagnerCO2` | 超出適用範圍就不比較 |

### 正確性檢查

測試涵蓋：臨界點滿足 P = P<sub>c</sub> 且 ∂P/∂V = 0、H − TS = RT ln φ 恆等式、解析偏差函數與數值積分一致、兩相逸壓相等、汽化熱符合 Clapeyron 方程式、低壓回到理想氣體、PR 與參考數據的誤差範圍。

### 使用限制

- 僅適用純物質，不含混合物。
- 不計算固相，因此低於三相點的結果沒有物理意義。
- 三次方程式無法準確描述臨界點附近。非常接近 T<sub>c</sub> 時程式會提示無法分辨兩相。

## 6. 參考資料

**理論與數據**

1. J. D. van der Waals, *Over de Continuïteit van den Gas- en Vloeistoftoestand*, Leiden, 1873.
2. D.-Y. Peng, D. B. Robinson, "A New Two-Constant Equation of State," *Ind. Eng. Chem. Fundam.* 15, 59–64 (1976).
3. R. Span, W. Wagner, "A New Equation of State for Carbon Dioxide…," *J. Phys. Chem. Ref. Data* 25, 1509 (1996).（CO₂ 臨界常數與蒸氣壓）
4. U. Setzmann, W. Wagner, *J. Phys. Chem. Ref. Data* 20, 1061 (1991).（CH₄）
5. R. Span et al., *J. Phys. Chem. Ref. Data* 29, 1361 (2000).（N₂）
6. K. Gao et al., *J. Phys. Chem. Ref. Data* 52, 013102 (2023).（NH₃）
7. W. Wagner, A. Pruß, *J. Phys. Chem. Ref. Data* 31, 387 (2002).（H₂O）
8. R. Schmidt, W. Wagner, *Fluid Phase Equilib.* 19, 175 (1985).（O₂ 參考方程式，經由 CoolProp 使用）

**網路資源**

9. NIST Chemistry WebBook 的 Antoine 參數：[CO₂](https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Mask=4)、[CH₄](https://webbook.nist.gov/cgi/cbook.cgi?ID=C74828&Mask=4)、[N₂](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7727379&Mask=4)、[NH₃](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7664417&Mask=4)、[H₂O](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=4)、[O₂](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=4)
10. Penn State PNG 520，[Peng-Robinson EOS](https://courses.ems.psu.edu/png520/node/1933)（核對 PR 方程式與三次式）

**軟體**

11. I. H. Bell et al., CoolProp, *Ind. Eng. Chem. Res.* 53, 2498 (2014)，[GitHub](https://github.com/CoolProp/CoolProp)。只用來產生 `data/` 的驗證數據，主程式不依賴它。
12. [NumPy](https://numpy.org)、[Matplotlib](https://matplotlib.org)、[pytest](https://pytest.org)

本專題使用 AI 工具協助開發，詳見 [AI_USAGE.md](AI_USAGE.md)。
