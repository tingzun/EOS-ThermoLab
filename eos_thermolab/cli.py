"""使用者介面：互動選單與命令列子指令共用同一組 run_* 函數。"""

import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np

from . import analysis, plotting
from .equilibrium import solve_saturation
from .fluids import FLUIDS, get_fluid
from .models import make_model

BAR = 1e5


# ---------- 輸出工具 ----------
def _width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def print_table(headers, rows):
    """中文字佔兩格寬，因此不能直接用 str.ljust 對齊。"""
    table = [headers] + [[str(cell) for cell in row] for row in rows]
    widths = [max(_width(row[i]) for row in table) for i in range(len(headers))]
    for index, row in enumerate(table):
        print("  ".join(cell + " " * (w - _width(cell)) for cell, w in zip(row, widths)).rstrip())
        if index == 0:
            print("  ".join("-" * w for w in widths))


def _number(value, fmt):
    return "-" if value is None else format(value, fmt)


# ---------- 功能 ----------
def run_state(fluid, T, P):
    print(f"\n{fluid.name} {fluid.key}：T = {T:g} K, P = {P / BAR:g} bar"
          f"（Tr = {T / fluid.Tc:.3f}, Pr = {P / fluid.Pc:.3f}）\n")
    rows = [(s.model, s.phase, f"{s.Z:.5f}", f"{s.V * 1e6:.3f}", f"{s.phi:.5f}",
             f"{s.H_dep / 1e3:.4f}", f"{s.S_dep:.4f}",
             ", ".join(f"{z:.5f}" for z in s.roots))
            for s in analysis.compare_states(fluid, T, P)]
    print_table(["模型", "穩定相", "Z", "V (cm³/mol)", "φ", "ΔHdep (kJ/mol)",
                 "ΔSdep (J/mol·K)", "所有 Z 根"], rows)
    if T < fluid.Tc:
        print()
        for name in ("vdW", "PR"):
            try:
                sat = solve_saturation(make_model(name, fluid), T)
                print(f"{name} 在此溫度的飽和蒸氣壓 Psat = {sat.P / BAR:.4f} bar")
            except ValueError as error:
                print(f"{name}：{error}")


def run_saturation(fluid, model_name, t_min, t_max, n, out_dir):
    rows = analysis.saturation_curve(fluid, model_name, np.linspace(t_min, t_max, n))
    print(f"\n{fluid.name} {fluid.key} 飽和性質（{rows[0]['model']} + Maxwell 等面積法）\n")
    print_table(["T (K)", "Psat (bar)", "VL (cm³/mol)", "VV (cm³/mol)", "ΔHvap (kJ/mol)",
                 "實驗 Psat (bar)", "誤差 (%)"],
                [(f"{r['T_K']:.2f}", f"{r['Psat_bar']:.5g}", f"{r['VL_cm3_mol']:.2f}",
                  f"{r['VV_cm3_mol']:.5g}", f"{r['dHvap_kJ_mol']:.3f}",
                  _number(r["Psat_exp_bar"], ".5g"), _number(r["error_pct"], "+.2f"))
                 for r in rows])
    path = analysis.write_csv(rows, Path(out_dir) / f"{fluid.key}_{rows[0]['model']}_saturation.csv")
    print(f"\n已匯出 {path}")


def run_benchmark(out_dir):
    all_rows, summary = [], []
    for fluid in FLUIDS.values():
        errors = []
        for name in ("vdW", "PR"):
            rows = analysis.saturation_curve(fluid, name, analysis.default_temperatures(fluid))
            all_rows += rows
            errors.append(analysis.mean_abs_error(rows))
        compared = [r for r in rows if r["error_pct"] is not None]
        if not compared:  # 新增的流體若沒有實驗關聯式，就只出現在第二張表
            continue
        summary.append((fluid.key, f"{compared[0]['T_K']:.0f}-{compared[-1]['T_K']:.0f}",
                        len(compared), f"{errors[0]:.1f}", f"{errors[1]:.2f}",
                        "; ".join(dict.fromkeys(r["exp_source"] for r in compared))))
    print("\n飽和蒸氣壓與實驗關聯式的平均絕對誤差 (AAD)\n")
    print_table(["流體", "溫度範圍 (K)", "點數", "vdW (%)", "PR (%)", "實驗數據來源"], summary)

    print("\n與多參數參考方程式（data/，由 CoolProp 產生）的平均絕對誤差 (%)\n")
    rows = []
    for fluid in FLUIDS.values():
        for name in ("Ideal", "vdW", "PR"):
            e = analysis.reference_errors(fluid, name)
            rows.append([fluid.key, name] + [_number(e[k], ".2f")
                                             for k in ("Z", "P", "VL", "VV", "dHvap")])
    print_table(["流體", "模型", "單相區 Z", "Psat", "VL", "VV", "ΔHvap"], rows)
    path = analysis.write_csv(all_rows, Path(out_dir) / "benchmark.csv")
    print(f"\n第一張表的逐點結果已匯出 {path}")


def run_plot(fluid, kind, model_name, out_dir, show=False):
    out = Path(out_dir)
    jobs = {
        "pv": lambda: plotting.plot_pv(fluid, model_name, out / f"{fluid.key}_{model_name}_PV.png"),
        "pt": lambda: plotting.plot_pt(fluid, out / f"{fluid.key}_PT.png"),
        "z": lambda: plotting.plot_z(fluid, out / f"{fluid.key}_Z.png"),
    }
    print()
    for key in (jobs if kind == "all" else [kind]):
        print(f"已儲存 {jobs[key]()}")
    if show:
        plotting.show_all()
    plotting.close_all()


def run_tank(fluid, T, P, liters):
    print(f"\n{liters:g} L 鋼瓶裝 {fluid.name} {fluid.key}，T = {T:g} K, P = {P / BAR:g} bar\n")
    rows = analysis.tank_mass(fluid, T, P, liters * 1e-3)
    pr_mass = rows[-1][1]
    print_table(["模型", "狀態", "Z", "質量 (kg)", "與 PR 的差異 (%)"],
                [(s.model, s.phase, f"{s.Z:.4f}", f"{m:.3f}", f"{100 * (m / pr_mass - 1):+.1f}")
                 for s, m in rows])


# ---------- 互動選單 ----------
MENU = """
================ EOS-ThermoLab ================
 1. 單點狀態計算（三種模型比較）
 2. 飽和性質表（Maxwell 等面積法，匯出 CSV）
 3. 五種流體基準驗證（對照實驗數據）
 4. 繪圖（P-V、P-T、Z-Pr，匯出 PNG）
 5. 應用案例：高壓鋼瓶能裝多少氣體
 0. 離開
==============================================="""


def _ask(prompt, default, convert):
    while True:
        text = input(f"{prompt} [{default}]：").strip()
        try:
            return convert(text or default)
        except ValueError as error:
            print(f"  輸入無效：{error}")


def _positive(text):
    value = float(text)
    if not (np.isfinite(value) and value > 0):
        raise ValueError("必須是大於 0 的數字")
    return value


def _count(text):
    value = int(text)
    if value < 1:
        raise ValueError("點數至少為 1")
    return value


def _cubic_name(text):
    for name in ("PR", "vdW"):
        if name.lower() == text.strip().lower():
            return name
    raise ValueError("請輸入 PR 或 vdW")


def _plot_kind(text):
    kind = text.strip().lower()
    if kind not in ("pv", "pt", "z", "all"):
        raise ValueError("請輸入 pv、pt、z 或 all")
    return kind


def interactive(out_dir="results"):
    fluid_prompt = f"流體 ({'/'.join(FLUIDS)})"
    while True:
        print(MENU)
        try:
            choice = input("請選擇功能：").strip()
            if choice == "0":
                return
            if choice == "1":
                fluid = _ask(fluid_prompt, "CO2", get_fluid)
                run_state(fluid, _ask("溫度 (K)", "280", _positive),
                          _ask("壓力 (bar)", "30", _positive) * BAR)
            elif choice == "2":
                fluid = _ask(fluid_prompt, "CO2", get_fluid)
                model = _ask("模型 (PR/vdW)", "PR", _cubic_name)
                low = _ask("最低溫度 (K)", f"{np.ceil(fluid.Tt):.0f}", _positive)
                high = _ask("最高溫度 (K)", f"{0.99 * fluid.Tc:.0f}", _positive)
                run_saturation(fluid, model, low, high, _ask("點數", "10", _count), out_dir)
            elif choice == "3":
                run_benchmark(out_dir)
            elif choice == "4":
                fluid = _ask(fluid_prompt, "CO2", get_fluid)
                kind = _ask("圖表 (pv/pt/z/all)", "all", _plot_kind)
                model = _ask("P-V 圖使用的模型 (PR/vdW)", "PR", _cubic_name)
                run_plot(fluid, kind, model, out_dir, show=True)
            elif choice == "5":
                fluid = _ask(fluid_prompt, "CH4", get_fluid)
                run_tank(fluid, _ask("溫度 (K)", "298.15", _positive),
                         _ask("壓力 (bar)", "200", _positive) * BAR,
                         _ask("鋼瓶容積 (L)", "50", _positive))
            else:
                print("請輸入 0 到 5。")
        except ValueError as error:
            print(f"無法計算：{error}")
        except EOFError:
            return


# ---------- 命令列 ----------
def _argument(convert):
    """讓 argparse 顯示我們自己的中文錯誤訊息。"""
    def wrapped(text):
        try:
            return convert(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(str(error)) from None
    return wrapped


def build_parser():
    parser = argparse.ArgumentParser(
        prog="main.py", description="EOS-ThermoLab 真實氣體熱力學與氣液相平衡分析")
    parser.add_argument("--out", default="results", help="CSV 與 PNG 的輸出資料夾")
    sub = parser.add_subparsers(dest="command")

    def add(name, help_text, needs_fluid=True):
        command = sub.add_parser(name, help=help_text)
        if needs_fluid:
            command.add_argument("fluid", type=_argument(get_fluid), help="/".join(FLUIDS))
        return command

    positive, cubic = _argument(_positive), _argument(_cubic_name)

    p = add("state", "單點狀態計算")
    p.add_argument("-T", type=positive, required=True, help="溫度 (K)")
    p.add_argument("-P", type=positive, required=True, help="壓力 (bar)")

    p = add("sat", "飽和性質表")
    p.add_argument("--model", type=cubic, default="PR", help="PR 或 vdW")
    p.add_argument("--tmin", type=positive, help="最低溫度 (K)")
    p.add_argument("--tmax", type=positive, help="最高溫度 (K)")
    p.add_argument("-n", type=_argument(_count), default=10, help="點數")

    add("benchmark", "五種流體基準驗證", needs_fluid=False)

    p = add("plot", "繪圖")
    p.add_argument("--kind", type=_argument(_plot_kind), default="all", help="pv、pt、z 或 all")
    p.add_argument("--model", type=cubic, default="PR", help="P-V 圖使用的模型")
    p.add_argument("--show", action="store_true", help="存檔後開啟視窗")

    p = add("tank", "高壓鋼瓶裝載量")
    p.add_argument("-T", type=positive, default=298.15, help="溫度 (K)")
    p.add_argument("-P", type=positive, default=200.0, help="壓力 (bar)")
    p.add_argument("-V", type=positive, default=50.0, help="容積 (L)")
    return parser


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # 舊版 Windows 編碼印不出的字元以 ? 代替
    args = build_parser().parse_args(argv)
    try:
        if args.command is None:
            interactive(args.out)
        elif args.command == "state":
            run_state(args.fluid, args.T, args.P * BAR)
        elif args.command == "sat":
            run_saturation(args.fluid, args.model, args.tmin or args.fluid.Tt * 1.005,
                           args.tmax or 0.99 * args.fluid.Tc, args.n, args.out)
        elif args.command == "benchmark":
            run_benchmark(args.out)
        elif args.command == "plot":
            run_plot(args.fluid, args.kind, args.model, args.out, args.show)
        elif args.command == "tank":
            run_tank(args.fluid, args.T, args.P * BAR, args.V)
    except ValueError as error:
        print(f"錯誤：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
    return 0
