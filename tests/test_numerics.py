import math

import numpy as np
import pytest

from eos_thermolab.numerics import bisect, cardano_raw, simpson, solve_cubic


def coefficients(r1, r2, r3):
    return -(r1 + r2 + r3), r1 * r2 + r1 * r3 + r2 * r3, -r1 * r2 * r3


@pytest.mark.parametrize("roots", [(1, 2, 3), (-5, 0.1, 4), (0.05, 0.2, 0.7), (2, 2, 5)])
def test_cubic_three_real_roots(roots):
    assert solve_cubic(*coefficients(*roots)) == pytest.approx(sorted(roots), rel=1e-7)


def test_cubic_single_real_root():
    # (x - 2)(x² + x + 1)
    assert solve_cubic(-1, -1, -2) == pytest.approx([2.0])


def test_cubic_triple_root():
    assert solve_cubic(-3, 3, -1)[0] == pytest.approx(1.0)


def test_tiny_roots_survive_low_pressure():
    """回歸測試：低壓時小根曾被 Cardano 的捨入誤差吃掉。"""
    tiny = (3e-12, 8e-11, 1.0)
    assert solve_cubic(*coefficients(*tiny)) == pytest.approx(tiny, rel=1e-9)
    raw = cardano_raw(*coefficients(*tiny))
    assert len(raw) < 3 or abs(raw[0] / tiny[0] - 1) > 1e-3


def test_simpson_exact_for_cubic_and_fourth_order():
    assert simpson(lambda x: x**3 - x, 0, 2, 2) == pytest.approx(2.0)
    errors = [abs(simpson(np.sin, 0, math.pi, n) - 2.0) for n in (10, 20)]
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.05)
    with pytest.raises(ValueError):
        simpson(np.sin, 0, 1, 3)


def test_bisect():
    assert bisect(lambda x: x * x - 2, 0, 2) == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError):
        bisect(lambda x: x * x + 1, 0, 2)
