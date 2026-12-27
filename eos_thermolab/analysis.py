"""把核心計算組合成使用者要的結果：狀態比較、飽和曲線、基準驗證、鋼瓶應用。"""

import csv
from pathlib import Path

import numpy as np

from .equilibrium import solve_saturation
from .models import MODELS, make_model

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def compare_states(fluid, T, P):
    """同一個 (T, P) 下三種模型的 StateResult。"""
    return [make_model(name, fluid).state(T, P) for name in MODELS]


def saturation_curve(fluid, model_name, temperatures):
    """逐溫度求飽和性質，回傳可直接輸出 CSV 的 dict 清單。"""
    eos = make_model(model_name, fluid)
    rows = []
    for T in temperatures:
        sat = solve_saturation(eos, float(T))
        ref = fluid.experimental_psat(float(T))
        rows.append({
            "fluid": fluid.key,
            "model": eos.name,
            "T_K": float(T),
            "Tr": float(T) / fluid.Tc,
            "Psat_bar": sat.P / 1e5,
            "VL_cm3_mol": sat.VL * 1e6,
            "VV_cm3_mol": sat.VV * 1e6,
            "dHvap_kJ_mol": sat.dHvap / 1e3,
            "dSvap_J_molK": sat.dSvap,
            "fugacity_gap": sat.fugacity_gap,
            "Psat_exp_bar": ref[0] / 1e5 if ref else None,
            "error_pct": 100.0 * (sat.P / ref[0] - 1.0) if ref else None,
            "exp_source": ref[1] if ref else "",
        })
    return rows


def default_temperatures(fluid, n=12):
    """從略高於三相點到 0.99 Tc 的等間距溫度。"""
    return np.linspace(fluid.Tt * 1.005, 0.99 * fluid.Tc, n)


def mean_abs_error(rows):
    """平均絕對百分誤差 (AAD%)，忽略沒有實驗值的溫度；全無時回傳 None。"""
    errors = [abs(r["error_pct"]) for r in rows if r["error_pct"] is not None]
    return sum(errors) / len(errors) if errors else None


def load_reference(name):
    """讀取多參數參考方程式產生的數據（由 scripts/generate_reference.py 建立）。"""
    with open(DATA_DIR / name, encoding="utf-8-sig", newline="") as handle:
        return [{k: (v if k == "fluid" else float(v)) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def reference_errors(fluid, model_name):
    """與參考方程式比較，回傳 Psat、VL、VV、ΔHvap 與單相區 Z 的 AAD%。"""
    eos = make_model(model_name, fluid)
    errors = {"P": [], "VL": [], "VV": [], "dHvap": [], "Z": []}
    for row in load_reference("reference_z.csv"):
        if row["fluid"] == fluid.key:
            errors["Z"].append(eos.state(row["T_K"], row["P_Pa"]).Z / row["Z"] - 1.0)
    if model_name != "Ideal":  # 理想氣體沒有液相，無法計算飽和性質
        for row in load_reference("reference_saturation.csv"):
            if row["fluid"] == fluid.key:
                sat = solve_saturation(eos, row["T_K"])
                errors["P"].append(sat.P / row["P_Pa"] - 1.0)
                errors["VL"].append(sat.VL / row["VL_m3_mol"] - 1.0)
                errors["VV"].append(sat.VV / row["VV_m3_mol"] - 1.0)
                errors["dHvap"].append(sat.dHvap / row["dHvap_J_mol"] - 1.0)
    return {k: 100.0 * float(np.mean(np.abs(v))) if v else None for k, v in errors.items()}


def tank_mass(fluid, T, P, volume):
    """鋼瓶應用：體積 volume [m³] 的容器在 (T, P) 下能裝多少氣體 [kg]。"""
    rows = []
    for state in compare_states(fluid, T, P):
        rows.append((state, volume / state.V * fluid.M))
    return rows


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig 讓 Excel 直接開啟時中文不會變亂碼
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path
