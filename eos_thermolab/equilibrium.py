"""Maxwell 等面積法求純物質氣液相平衡。

給定 T < Tc，尋找壓力 P 使 S 型迴圈上下兩塊面積相等：

    F(P) = ∫_{VL}^{VV} P_eos(V) dV - P·(VV - VL) = 0

dF/dP = -(VV - VL) < 0，F 對 P 單調遞減，所以二分法必定收斂到唯一解。
"""

from dataclasses import dataclass

import numpy as np

from .models import R
from .numerics import bisect, simpson


@dataclass(frozen=True)
class SaturationResult:
    model: str
    T: float
    P: float               # 飽和蒸氣壓 [Pa]
    VL: float              # 飽和液體莫耳體積 [m³/mol]
    VV: float              # 飽和蒸氣莫耳體積 [m³/mol]
    dHvap: float           # 汽化熱 [J/mol]
    dSvap: float           # 汽化熵 [J/(mol·K)]
    area_residual: float   # |F(P)|/(RT)，等面積條件的殘差
    fugacity_gap: float    # |ln φL - ln φV|，獨立檢查


def spinodal_volumes(eos, T, n_grid=2000):
    """旋節點 (dP/dV = 0) 的兩個莫耳體積：先在 ln V 網格找不穩定區，再向兩側二分。"""
    if T >= eos.fluid.Tc:
        raise ValueError(f"T = {T:g} K 不低於臨界溫度 {eos.fluid.Tc:g} K，沒有氣液共存")

    def slope(v):
        return eos.dPdV(T, v)

    v_max = max(100.0 * eos.Vc, 4.0 * eos.a(T) / (R * T))  # 遠大於氣相旋節點
    v_mid = _unstable_volume(eos, T, n_grid)
    return bisect(slope, 1.0001 * eos.b, v_mid), bisect(slope, v_mid, v_max)


def _unstable_volume(eos, T, n_grid):
    """回傳一個落在不穩定區（dP/dV > 0）的體積，供二分法當內側端點。"""
    grid = np.append(np.geomspace(1.01 * eos.b, 100.0 * eos.Vc, n_grid), eos.Vc)
    slopes = eos.dPdV(T, grid)
    best = int(np.argmax(slopes))
    if slopes[best] <= 0:
        raise ValueError(f"T = {T:g} K 太接近臨界點，數值上無法分辨兩相")
    return float(grid[best])


def loop_integral(eos, T, v_l, v_v, n=2000):
    """∫ P dV。令 V = e^u，則 ∫ P dV = ∫ P·V du，網格在液相側自動加密。"""
    return simpson(lambda u: eos.pressure(T, np.exp(u)) * np.exp(u),
                   np.log(v_l), np.log(v_v), n)


def solve_saturation(eos, T, n_simpson=2000):
    """回傳 SaturationResult；T 必須低於臨界溫度。"""
    if not (np.isfinite(T) and T > 0):
        raise ValueError("溫度必須是大於 0 的有限數值 (K)")
    v_sl, v_sv = spinodal_volumes(eos, T)
    p_high = eos.pressure(T, v_sv)
    # 低溫時液相旋節點壓力為負，Psat 仍必須為正，因此下限取一個極小正值
    p_low = max(eos.pressure(T, v_sl), 1e-12 * p_high)

    def coexisting_volumes(p):
        roots = eos.z_roots(T, p)
        if len(roots) < 3:
            raise ValueError(f"T = {T:g} K 太接近臨界點，數值上無法分辨兩相")
        return roots[0] * R * T / p, roots[-1] * R * T / p

    def area_difference(ln_p):
        p = float(np.exp(ln_p))
        v_l, v_v = coexisting_volumes(p)
        return (loop_integral(eos, T, v_l, v_v, n_simpson) - p * (v_v - v_l)) / (R * T)

    # 在 ln P 上二分：低溫時 Psat 可跨越許多數量級；端點內縮以確保有三個實根
    span = np.log(p_high) - np.log(p_low)
    ln_p = bisect(area_difference, np.log(p_low) + 1e-9 * span, np.log(p_high) - 1e-9 * span)
    p = float(np.exp(ln_p))
    v_l, v_v = coexisting_volumes(p)
    z_l, z_v = p * v_l / (R * T), p * v_v / (R * T)
    return SaturationResult(
        model=eos.name, T=T, P=p, VL=v_l, VV=v_v,
        dHvap=eos.h_departure(T, p, z_v) - eos.h_departure(T, p, z_l),
        dSvap=eos.s_departure(T, p, z_v) - eos.s_departure(T, p, z_l),
        area_residual=abs(area_difference(ln_p)),
        fugacity_gap=abs(eos.ln_phi(T, p, z_l) - eos.ln_phi(T, p, z_v)),
    )
