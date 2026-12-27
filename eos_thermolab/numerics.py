"""純數值方法：Cardano 三次方程式、Newton-Raphson、合成 Simpson 1/3、二分法。

這個模組不含任何熱力學，因此可以單獨用已知答案的數學題來測試。
"""

import math

import numpy as np


def newton_polish(coeffs, x0, tol=1e-14, max_iter=50):
    """以 Newton-Raphson 修正 x³ + c2·x² + c1·x + c0 = 0 的近似根。

    只接受讓殘差變小的步伐，所以在重根附近（導數趨近 0）也不會發散。
    """
    c2, c1, c0 = coeffs

    def f(x):
        return ((x + c2) * x + c1) * x + c0

    x, fx = x0, f(x0)
    for _ in range(max_iter):
        slope = (3.0 * x + 2.0 * c2) * x + c1
        if fx == 0.0 or slope == 0.0:
            break
        x_new = x - fx / slope
        f_new = f(x_new)
        if abs(f_new) >= abs(fx):
            break
        converged = abs(x_new - x) <= tol * max(abs(x_new), 1e-300)
        x, fx = x_new, f_new
        if converged:
            break
    return x


def cardano_raw(c2, c1, c0):
    """Cardano 解析法求 x³ + c2·x² + c1·x + c0 = 0 的實根（未經 Newton 修正）。

    先令 x = t - c2/3 消去二次項得 t³ + p·t + q = 0，再看判別式
    D = (q/2)² + (p/3)³：D > 0 為一實根，D <= 0 為三實根（改用三角函數形式，
    避免對複數開立方）。
    """
    p = c1 - c2 * c2 / 3.0
    q = 2.0 * c2**3 / 27.0 - c2 * c1 / 3.0 + c0
    shift = -c2 / 3.0
    disc = (q / 2.0) ** 2 + (p / 3.0) ** 3

    if disc > 0.0:
        # 取絕對值較大的那個立方根，另一個由 u·v = -p/3 得到，避免相減抵消
        root = math.sqrt(disc)
        s = -q / 2.0 - math.copysign(root, q)
        u = math.copysign(abs(s) ** (1.0 / 3.0), s)
        v = -p / (3.0 * u)
        return [u + v + shift]
    if p == 0.0:
        return [shift]
    r = 2.0 * math.sqrt(-p / 3.0)
    cos_arg = max(-1.0, min(1.0, 3.0 * q / (p * r)))
    theta = math.acos(cos_arg) / 3.0
    return sorted(r * math.cos(theta - 2.0 * math.pi * k / 3.0) + shift for k in range(3))


def solve_cubic(c2, c1, c0):
    """回傳所有實根（由小到大）：Cardano 給初值，Newton 修正，再降階求另外兩根。

    低壓時兩個小根只有 1e-12 量級，會被 Cardano 公式中 cos θ ≈ 1 的捨入誤差
    淹沒，甚至整個消失。因此只信任絕對值最大的根 x1，再用根與係數的關係

        x2·x3 = -c0/x1,    x2 + x3 = (c1 - x2·x3)/x1

    解二次方程式，兩式都沒有大數相減，小根仍有接近機器精度的相對準確度。
    """
    coeffs = (c2, c1, c0)
    x1 = newton_polish(coeffs, max(cardano_raw(*coeffs), key=abs))
    if x1 == 0.0:
        return [0.0]
    product = -c0 / x1
    total = (c1 - product) / x1
    disc = total * total - 4.0 * product
    if disc < 0.0:
        return [x1]
    x2 = 0.5 * (total + math.copysign(math.sqrt(disc), total))
    x3 = product / x2 if x2 != 0.0 else 0.0
    return sorted([x1, newton_polish(coeffs, x2), newton_polish(coeffs, x3)])


def simpson(func, a, b, n=400):
    """合成 Simpson 1/3 法計算 ∫_a^b func(x) dx；n 為偶數個子區間。"""
    if n <= 0 or n % 2:
        raise ValueError("Simpson 1/3 法的區間數 n 必須是正偶數")
    x = np.linspace(a, b, n + 1)
    y = func(x)
    h = (b - a) / n
    return h / 3.0 * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]))


def bisect(func, a, b, rtol=1e-13, max_iter=200):
    """二分法求 func(x) = 0；func(a) 與 func(b) 必須異號。"""
    fa, fb = func(a), func(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if (fa > 0) == (fb > 0):
        raise ValueError("二分法的區間端點必須異號")
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = func(mid)
        if fm == 0.0 or abs(b - a) <= rtol * abs(mid):
            return mid
        if (fm > 0) == (fa > 0):
            a, fa = mid, fm
        else:
            b = mid
    return 0.5 * (a + b)
