"""各流體的物性常數與「實驗端」的飽和蒸氣壓關聯式。

臨界常數與離心因子取自各流體的參考狀態方程式（見 README 參考資料），
Antoine 參數取自 NIST Chemistry WebBook：log10(P/bar) = A - B / (T/K + C)。
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Antoine:
    t_min: float
    t_max: float
    A: float
    B: float
    C: float
    source: str

    def pressure(self, T):
        return 10.0 ** (self.A - self.B / (T + self.C)) * 1e5


@dataclass(frozen=True)
class SpanWagnerCO2:
    """Span & Wagner (1996) 的 CO2 氣液飽和蒸氣壓輔助方程式。

    NIST WebBook 的 CO2 Antoine 參數只適用 154-196 K，低於三相點 216.59 K，
    那是「乾冰昇華」壓力而不是氣液平衡，不能拿來與本程式比較。
    """

    t_min: float = 216.592
    t_max: float = 304.1282
    source: str = "Span & Wagner 1996"

    def pressure(self, T):
        tau = 1.0 - T / self.t_max
        series = (-7.0602087 * tau + 1.9391218 * tau**1.5
                  - 1.6463597 * tau**2 - 3.2995634 * tau**4)
        return 7.3773e6 * math.exp(self.t_max / T * series)


@dataclass(frozen=True)
class Fluid:
    key: str
    name: str
    Tc: float      # 臨界溫度 [K]
    Pc: float      # 臨界壓力 [Pa]
    omega: float   # 離心因子 [-]
    M: float       # 莫耳質量 [kg/mol]
    Tt: float      # 三相點溫度 [K]
    correlations: tuple

    def experimental_psat(self, T):
        """回傳 (Psat [Pa], 資料來源)；T 不在任何關聯式適用範圍時回傳 None。"""
        if T < self.Tt:
            return None
        for corr in self.correlations:
            if corr.t_min <= T <= corr.t_max:
                return corr.pressure(T), corr.source
        return None


FLUIDS = {
    f.key: f
    for f in (
        Fluid("CO2", "二氧化碳", 304.1282, 7.3773e6, 0.22394, 44.0098e-3, 216.592,
              (SpanWagnerCO2(),)),
        Fluid("CH4", "甲烷", 190.564, 4.5992e6, 0.01142, 16.0428e-3, 90.6941,
              (Antoine(90.99, 189.99, 3.9895, 443.028, -0.49, "Prydz & Goodwin 1972"),)),
        Fluid("N2", "氮氣", 126.192, 3.3958e6, 0.0372, 28.01348e-3, 63.151,
              (Antoine(63.14, 126.0, 3.7362, 264.651, -6.788, "Edejer & Thodos 1967"),)),
        Fluid("NH3", "氨", 405.56, 11.3634e6, 0.25569, 17.03052e-3, 195.495,
              (Antoine(239.6, 371.5, 4.86886, 1113.928, -10.409, "Stull 1947"),
               Antoine(164.0, 239.6, 3.18757, 506.713, -80.78, "Stull 1947"))),
        Fluid("H2O", "水", 647.096, 22.064e6, 0.34429, 18.015268e-3, 273.16,
              (Antoine(273.0, 303.0, 5.40221, 1838.675, -31.737, "Bridgeman & Aldrich 1964"),
               Antoine(303.0, 333.5, 5.20389, 1733.926, -39.485, "Bridgeman & Aldrich 1964"),
               Antoine(333.5, 363.0, 5.0768, 1659.793, -45.854, "Bridgeman & Aldrich 1964"),
               Antoine(363.0, 373.5, 5.08354, 1663.125, -45.622, "Bridgeman & Aldrich 1964"),
               Antoine(379.0, 573.0, 3.55959, 643.748, -198.043, "Liu & Lindsay 1970"))),
        Fluid("O2", "氧氣", 154.58, 5.043e6, 0.0222, 31.9988e-3, 54.36,
              (Antoine(54.36, 154.33, 3.9523, 340.024, -4.144, "Brower & Thodos 1968"),)),
    )
}


def get_fluid(key):
    for name, fluid in FLUIDS.items():
        if name.lower() == str(key).strip().lower():
            return fluid
    raise ValueError(f"不支援的流體 {key!r}，可用：{', '.join(FLUIDS)}")
