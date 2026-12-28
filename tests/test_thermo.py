import math

import numpy as np
import pytest

from eos_thermolab import (FLUIDS, IdealGas, PengRobinson, VanDerWaals, get_fluid,
                           solve_saturation)
from eos_thermolab.analysis import load_reference
from eos_thermolab.models import GAS, LIQUID, SUPERCRITICAL, VAPOR, R
from eos_thermolab.numerics import simpson

CUBICS = (VanDerWaals, PengRobinson)
CO2 = get_fluid("co2")


@pytest.mark.parametrize("cls", CUBICS)
@pytest.mark.parametrize("fluid", FLUIDS.values(), ids=lambda f: f.key)
def test_critical_point_is_inflection(cls, fluid):
    """臨界點必須滿足 P = Pc 且 dP/dV = 0，藉此檢查 a、b、Vc。"""
    eos = cls(fluid)
    assert eos.pressure(fluid.Tc, eos.Vc) == pytest.approx(fluid.Pc, rel=1e-9)
    assert eos.dPdV(fluid.Tc, eos.Vc) * eos.Vc / fluid.Pc == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("cls", CUBICS)
@pytest.mark.parametrize("T,P", [(250, 1e5), (280, 3e6), (280, 1e7), (320, 1e7), (500, 5e7)])
def test_roots_and_gibbs_identity(cls, T, P):
    eos = cls(CO2)
    s = eos.state(T, P)
    assert eos.pressure(T, s.V) == pytest.approx(P, rel=1e-9)
    # G_dep = H_dep - T·S_dep = RT ln φ
    assert s.H_dep - T * s.S_dep == pytest.approx(R * T * s.ln_phi, rel=1e-9)


@pytest.mark.parametrize("cls", CUBICS)
def test_departures_match_numerical_integration(cls):
    """解析偏差函數 vs. 直接由定義 ln φ = ∫(Z-1)/P dP 與 H_dep = -RT² ∂lnφ/∂T。"""
    eos, T, P = cls(CO2), 330.0, 9e6
    s = eos.state(T, P)

    def integrand(p):
        return np.array([(eos.state(T, x).Z - 1) / x for x in p])

    assert simpson(integrand, 1.0, P, 2000) == pytest.approx(s.ln_phi, rel=1e-5)
    h = 0.01
    slope = (eos.state(T + h, P).ln_phi - eos.state(T - h, P).ln_phi) / (2 * h)
    assert -R * T * T * slope == pytest.approx(s.H_dep, rel=1e-6)


def test_low_pressure_reaches_ideal_gas():
    s = PengRobinson(CO2).state(300, 1.0)
    ideal = IdealGas(CO2).state(300, 1.0)
    assert s.V == pytest.approx(ideal.V, rel=1e-6)
    assert s.phi == pytest.approx(1, abs=1e-6)


def test_phase_labels():
    eos = PengRobinson(CO2)
    assert eos.state(280, 3e6).phase == VAPOR
    assert eos.state(280, 6e6).phase == LIQUID
    assert eos.state(320, 1e7).phase == SUPERCRITICAL
    assert eos.state(320, 1e6).phase == GAS


@pytest.mark.parametrize("cls", CUBICS)
@pytest.mark.parametrize("fluid", FLUIDS.values(), ids=lambda f: f.key)
def test_maxwell_satisfies_equal_fugacity_and_clapeyron(cls, fluid):
    eos = cls(fluid)
    # 包含整個溫度範圍：曾有一部分溫度會收斂到錯誤的下限壓力
    for T in np.linspace(fluid.Tt, 0.999 * fluid.Tc, 25):
        sat = solve_saturation(eos, T)
        assert sat.fugacity_gap < 1e-5
        assert sat.VL < sat.VV
    T = 0.8 * fluid.Tc
    sat = solve_saturation(eos, T)
    h = 1e-3 * T
    slope = (solve_saturation(eos, T + h).P - solve_saturation(eos, T - h).P) / (2 * h)
    assert T * (sat.VV - sat.VL) * slope == pytest.approx(sat.dHvap, rel=1e-4)


def test_vdw_reduced_vapor_pressure_is_universal():
    """對應狀態原理：vdW 的 Pr_sat(Tr) 與流體無關。"""
    values = [solve_saturation(VanDerWaals(f), 0.8 * f.Tc).P / f.Pc for f in FLUIDS.values()]
    assert values == pytest.approx([values[0]] * len(values), rel=1e-8)


def test_pr_against_reference_equations():
    for row in load_reference("reference_saturation.csv"):
        fluid = get_fluid(row["fluid"])
        sat = solve_saturation(PengRobinson(fluid), row["T_K"])
        assert sat.P == pytest.approx(row["P_Pa"], rel=0.08)
        assert sat.dHvap == pytest.approx(row["dHvap_J_mol"], rel=0.08)


def test_no_saturation_above_critical_temperature():
    with pytest.raises(ValueError):
        solve_saturation(PengRobinson(CO2), 310)


@pytest.mark.parametrize("T,P", [(0, 1e5), (300, -1), (math.nan, 1e5)])
def test_invalid_state_rejected(T, P):
    with pytest.raises(ValueError):
        PengRobinson(CO2).state(T, P)


def test_co2_sublimation_antoine_not_used():
    assert CO2.experimental_psat(190) is None
    assert CO2.experimental_psat(280)[0] == pytest.approx(4.1607e6, rel=1e-3)
