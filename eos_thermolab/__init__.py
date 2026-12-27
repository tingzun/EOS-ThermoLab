"""EOS-ThermoLab：真實氣體熱力學性質與氣液相平衡數值模擬分析系統。"""

from .equilibrium import SaturationResult, solve_saturation
from .fluids import FLUIDS, Fluid, get_fluid
from .models import IdealGas, PengRobinson, StateResult, VanDerWaals, make_model

__all__ = [
    "FLUIDS", "Fluid", "get_fluid",
    "IdealGas", "VanDerWaals", "PengRobinson", "StateResult", "make_model",
    "SaturationResult", "solve_saturation",
]
__version__ = "1.0.0"
