"""狀態方程式：理想氣體、Van der Waals、Peng-Robinson。

vdW 與 PR 都能寫成同一個通式（全程使用 SI 單位，V 為莫耳體積 m³/mol）：

    P = RT/(V - b) - a(T) / [(V + eps·b)(V + sig·b)]

    vdW: eps = sig = 0            PR: eps = 1 - √2, sig = 1 + √2

因此求根、偏差函數、相平衡只需在 CubicEOS 寫一次，子類別只提供參數。
"""

import math
from dataclasses import dataclass

from .numerics import solve_cubic

R = 8.314462618  # J/(mol·K)

LIQUID, VAPOR = "液相", "氣相"
SUPERCRITICAL, GAS = "超臨界流體", "氣體 (T>Tc)"


@dataclass(frozen=True)
class StateResult:
    """單一 (T, P) 狀態點的計算結果。"""

    model: str
    T: float
    P: float
    phase: str
    Z: float
    V: float        # m³/mol
    ln_phi: float
    H_dep: float    # H - H(理想氣體) [J/mol]
    S_dep: float    # S - S(理想氣體) [J/(mol·K)]
    roots: tuple    # 所有具物理意義的 Z 根

    @property
    def phi(self):
        return math.exp(self.ln_phi)


def _check_state(T, P):
    if not (math.isfinite(T) and math.isfinite(P) and T > 0 and P > 0):
        raise ValueError("溫度 (K) 與壓力必須是大於 0 的有限數值")


class IdealGas:
    name = "Ideal"

    def __init__(self, fluid):
        self.fluid = fluid

    def pressure(self, T, V):
        return R * T / V

    def state(self, T, P):
        _check_state(T, P)
        return StateResult(self.name, T, P, "理想氣體", 1.0, R * T / P,
                           0.0, 0.0, 0.0, (1.0,))


class CubicEOS:
    name = "Cubic"
    omega_a = omega_b = eps = sig = zc = None

    def __init__(self, fluid):
        self.fluid = fluid
        self.ac = self.omega_a * (R * fluid.Tc) ** 2 / fluid.Pc
        self.b = self.omega_b * R * fluid.Tc / fluid.Pc
        self.Vc = self.zc * R * fluid.Tc / fluid.Pc  # 模型自己的臨界體積

    # --- 子類別只需改寫這兩個函數 ---
    def alpha(self, T):
        return 1.0

    def dlnalpha_dlnT(self, T):
        return 0.0

    # --- P(V, T) 與其斜率 ---
    def a(self, T):
        return self.ac * self.alpha(T)

    def pressure(self, T, V):
        b = self.b
        return R * T / (V - b) - self.a(T) / ((V + self.eps * b) * (V + self.sig * b))

    def dPdV(self, T, V):
        b = self.b
        d1, d2 = V + self.eps * b, V + self.sig * b
        return -R * T / (V - b) ** 2 + self.a(T) * (d1 + d2) / (d1 * d2) ** 2

    # --- 三次方程式 ---
    def dimensionless(self, T, P):
        return self.a(T) * P / (R * T) ** 2, self.b * P / (R * T)

    def z_roots(self, T, P):
        """解 Z³ + c2·Z² + c1·Z + c0 = 0，只保留 Z > B（即 V > b）的根。"""
        A, B = self.dimensionless(T, P)
        u, w = self.eps + self.sig, self.eps * self.sig
        c2 = (u - 1.0) * B - 1.0
        c1 = A + w * B * B - u * B - u * B * B
        c0 = -(A * B + w * B * B + w * B**3)
        return [z for z in solve_cubic(c2, c1, c0) if z > B]

    # --- 偏差函數（解析式） ---
    def _attraction(self, Z, A, B):
        """引力項 (A/B)·I，其中 I = ln[(Z+sig·B)/(Z+eps·B)]/(sig-eps)；vdW 極限為 A/Z。"""
        if self.sig == self.eps:
            return A / (Z + self.eps * B)
        log_term = math.log((Z + self.sig * B) / (Z + self.eps * B))
        return A / B * log_term / (self.sig - self.eps)

    def ln_phi(self, T, P, Z):
        A, B = self.dimensionless(T, P)
        return Z - 1.0 - math.log(Z - B) - self._attraction(Z, A, B)

    def h_departure(self, T, P, Z):
        A, B = self.dimensionless(T, P)
        return R * T * (Z - 1.0 + (self.dlnalpha_dlnT(T) - 1.0) * self._attraction(Z, A, B))

    def s_departure(self, T, P, Z):
        A, B = self.dimensionless(T, P)
        return R * (math.log(Z - B) + self.dlnalpha_dlnT(T) * self._attraction(Z, A, B))

    # --- 狀態點 ---
    def state(self, T, P):
        """求 (T, P) 的穩定相：多根時選 ln φ 最小者（Gibbs 自由能最低）。"""
        _check_state(T, P)
        roots = self.z_roots(T, P)
        Z = min(roots, key=lambda z: self.ln_phi(T, P, z))
        V = Z * R * T / P
        return StateResult(self.name, T, P, self._phase(T, P, V), Z, V,
                           self.ln_phi(T, P, Z), self.h_departure(T, P, Z),
                           self.s_departure(T, P, Z), tuple(roots))

    def _phase(self, T, P, V):
        if T >= self.fluid.Tc:
            return SUPERCRITICAL if P >= self.fluid.Pc else GAS
        return LIQUID if V < self.Vc else VAPOR


class VanDerWaals(CubicEOS):
    name = "vdW"
    omega_a, omega_b, zc = 27.0 / 64.0, 1.0 / 8.0, 3.0 / 8.0
    eps = sig = 0.0


class PengRobinson(CubicEOS):
    name = "PR"
    # 由臨界點條件解出的完整精度常數（即文獻四捨五入後的 0.45724、0.07780、0.3074）
    omega_a, omega_b, zc = 0.457235528921, 0.0777960739039, 0.307401308699
    eps, sig = 1.0 - math.sqrt(2.0), 1.0 + math.sqrt(2.0)

    def __init__(self, fluid):
        super().__init__(fluid)
        w = fluid.omega
        self.kappa = 0.37464 + 1.54226 * w - 0.26992 * w * w

    def alpha(self, T):
        return (1.0 + self.kappa * (1.0 - math.sqrt(T / self.fluid.Tc))) ** 2

    def dlnalpha_dlnT(self, T):
        sqrt_tr = math.sqrt(T / self.fluid.Tc)
        return -self.kappa * sqrt_tr / (1.0 + self.kappa * (1.0 - sqrt_tr))


MODELS = {"Ideal": IdealGas, "vdW": VanDerWaals, "PR": PengRobinson}


def make_model(name, fluid):
    for key, cls in MODELS.items():
        if key.lower() == str(name).strip().lower():
            return cls(fluid)
    raise ValueError(f"不支援的模型 {name!r}，可用：{', '.join(MODELS)}")
