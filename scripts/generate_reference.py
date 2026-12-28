"""用 CoolProp 的多參數參考方程式產生驗證數據（只有重建 data/ 時才需要執行）。

    pip install -r requirements-dev.txt
    python scripts/generate_reference.py
"""

import csv
from pathlib import Path

import CoolProp.CoolProp as cp

NAMES = {"CO2": "CO2", "CH4": "Methane", "N2": "Nitrogen", "NH3": "Ammonia", "H2O": "Water",
         "O2": "Oxygen"}
DATA = Path(__file__).resolve().parent.parent / "data"


def write(name, header, rows):
    with open(DATA / name, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([[f"{x:.8g}" if isinstance(x, float) else x for x in r] for r in rows])


def main():
    saturation, states = [], []
    for key, name in NAMES.items():
        Tc, Pc = cp.PropsSI("Tcrit", name), cp.PropsSI("pcrit", name)
        for tr in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
            T = tr * Tc
            if T <= cp.PropsSI("Ttriple", name):
                continue
            liquid = [cp.PropsSI(q, "T", T, "Q", 0, name) for q in ("Dmolar", "Hmolar")]
            vapor = [cp.PropsSI(q, "T", T, "Q", 1, name) for q in ("Dmolar", "Hmolar")]
            saturation.append((key, T, cp.PropsSI("P", "T", T, "Q", 1, name), 1 / liquid[0],
                               1 / vapor[0], vapor[1] - liquid[1]))
        for tr in (1.1, 1.3, 1.6):
            for pr in (0.2, 0.5, 1.0, 2.0, 4.0):
                T, P = tr * Tc, pr * Pc
                states.append((key, T, P, cp.PropsSI("Z", "T", T, "P", P, name)))
    write("reference_saturation.csv",
          ["fluid", "T_K", "P_Pa", "VL_m3_mol", "VV_m3_mol", "dHvap_J_mol"], saturation)
    write("reference_z.csv", ["fluid", "T_K", "P_Pa", "Z"], states)


if __name__ == "__main__":
    main()
