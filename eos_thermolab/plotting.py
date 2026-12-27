"""Matplotlib 圖表：P-V 等溫線、P-T 飽和曲線、Z-Pr 壓縮因子圖。

圖中文字使用英文，避免不同作業系統缺少中文字型而出現方框。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter

from .analysis import default_temperatures
from .equilibrium import solve_saturation
from .models import make_model

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]           # 溫度由低到高
COLORS = {"PR": "#257de0", "vdW": "#f47230", "data": INK}      # 顏色固定對應模型


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.7)
    ax.tick_params(colors=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.set_axisbelow(True)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    return path


def plot_pv(fluid, model_name, path, reduced_temps=(0.85, 0.92, 1.0, 1.1)):
    """P-V 等溫線：實線為穩定狀態，虛線為 Maxwell 取代掉的 S 型迴圈，灰底為兩相區。"""
    eos = make_model(model_name, fluid)
    fig, ax = plt.subplots(figsize=(8, 5.6))

    # 越靠近臨界點取點越密，包絡線頂端才會平滑
    dome = [solve_saturation(eos, (1.0 - x * x) * fluid.Tc) for x in np.linspace(0.015, 0.7, 80)]
    v_dome = np.array([s.VL for s in dome] + [s.VV for s in reversed(dome)]) * 1e6
    p_dome = np.array([s.P for s in dome] + [s.P for s in reversed(dome)]) / 1e5
    ax.fill(v_dome, p_dome, color="#ededed", zorder=1)
    ax.plot(v_dome, p_dome, color=MUTED, linewidth=1.4, zorder=3, label="Coexistence curve")

    v_right = 40.0 * eos.b
    for tr, color in zip(reduced_temps, BLUES):
        T = tr * fluid.Tc
        label = f"T = {T:.1f} K (Tr = {tr:g})"
        v = np.geomspace(1.15 * eos.b, v_right, 1500)
        if tr < 1.0:
            sat = solve_saturation(eos, T)
            loop = np.geomspace(sat.VL, sat.VV, 600)
            ax.plot(loop * 1e6, eos.pressure(T, loop) / 1e5, "--", color=color,
                    linewidth=1.2, zorder=4)
            stable = np.concatenate([v[v < sat.VL], [sat.VL, sat.VV], v[v > sat.VV]])
            p = np.where((stable >= sat.VL) & (stable <= sat.VV), sat.P,
                         eos.pressure(T, stable))
            ax.plot(stable * 1e6, p / 1e5, color=color, linewidth=2, zorder=5, label=label)
        else:
            ax.plot(v * 1e6, eos.pressure(T, v) / 1e5, color=color, linewidth=2,
                    zorder=5, label=label)

    ax.plot([], [], "--", color=MUTED, linewidth=1.2, label="EOS loop (metastable/unstable)")
    ax.plot(eos.Vc * 1e6, fluid.Pc / 1e5, "o", color=INK, markersize=8,
            markeredgecolor="white", zorder=6, label="Critical point")
    ax.set_xscale("log")
    ax.set_xlim(1.15 * eos.b * 1e6, v_right * 1e6)
    ax.set_ylim(0, 2.0 * fluid.Pc / 1e5)
    _style(ax, f"{fluid.key} P-V isotherms, {eos.name} model",
           "Molar volume V (cm³/mol, log scale)", "Pressure P (bar)")
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    return _save(fig, path)


def plot_pt(fluid, path):
    """P-T 飽和蒸氣壓曲線：vdW 與 PR 對照實驗關聯式。"""
    fig, ax = plt.subplots(figsize=(8, 5.6))
    temps = default_temperatures(fluid, 40)
    for name in ("vdW", "PR"):
        eos = make_model(name, fluid)
        p = [solve_saturation(eos, T).P / 1e5 for T in temps]
        ax.plot(np.append(temps, fluid.Tc), np.append(p, fluid.Pc / 1e5),
                color=COLORS[name], linewidth=2, label=f"{name} (Maxwell)")
    points = [(T, fluid.experimental_psat(T)) for T in default_temperatures(fluid, 14)]
    points = [(T, ref[0] / 1e5) for T, ref in points if ref]
    ax.plot(*zip(*points), "o", color=COLORS["data"], markersize=7, markeredgecolor="white",
            label="Experimental correlation")
    ax.plot(fluid.Tc, fluid.Pc / 1e5, "D", color=INK, markersize=8, markeredgecolor="white",
            label="Critical point")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda p, _: f"{p:g}"))
    if fluid.Pc / 1e5 / min(p for _, p in points) < 50:  # 跨不到兩個數量級時才標次刻度
        ax.yaxis.set_minor_formatter(FuncFormatter(
            lambda p, _: f"{p:g}" if f"{p:e}"[0] in "25" else ""))
    else:
        ax.yaxis.set_minor_formatter(NullFormatter())
    _style(ax, f"{fluid.key} vapor pressure: model vs. experiment",
           "Temperature T (K)", "Saturation pressure (bar, log scale)")
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower right")
    return _save(fig, path)


def plot_z(fluid, path, reduced_temps=(1.05, 1.2, 1.5, 2.0)):
    """Z-Pr 壓縮因子圖：實線 PR、虛線 vdW、水平點線為理想氣體。"""
    fig, ax = plt.subplots(figsize=(8, 5.6))
    pr_grid = np.linspace(0.01, 8.0, 300)
    models = [(make_model("PR", fluid), "-", 2.0), (make_model("vdW", fluid), "--", 1.2)]
    for tr, color in zip(reduced_temps, BLUES):
        for eos, style, width in models:
            z = [eos.state(tr * fluid.Tc, pr * fluid.Pc).Z for pr in pr_grid]
            ax.plot(pr_grid, z, style, color=color, linewidth=width,
                    label=f"Tr = {tr:g}" if style == "-" else None)
    ax.axhline(1.0, color=INK, linewidth=1.2, linestyle=":", label="Ideal gas (Z = 1)")
    ax.plot([], [], "-", color=MUTED, linewidth=2, label="PR")
    ax.plot([], [], "--", color=MUTED, linewidth=1.2, label="vdW")
    ax.set_xlim(0, 8)
    _style(ax, f"{fluid.key} compressibility factor",
           "Reduced pressure Pr = P/Pc", "Compressibility factor Z")
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, ncols=2, loc="lower right")
    return _save(fig, path)


def close_all():
    plt.close("all")


def show_all():
    plt.show()
