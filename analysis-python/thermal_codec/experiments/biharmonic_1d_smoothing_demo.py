"""
1D inpainting using boundary points before and after each gap.

We use a few known points just before and after each gap to estimate the
function dynamics (slope) near the boundary. Fills are then based on
u(a), u(b) and estimated u'(a), u'(b), so order 3 (quadratic) and order 4
(cubic) can blend smoothly with the neighborhood instead of sharp linear.

Uses only NumPy and Matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

GAPS = [(0.18, 0.32), (0.42, 0.58), (0.68, 0.82)]
# Number of points placed evenly before/after each gap (for dynamics)
N_NEAR_BEFORE = 3
N_NEAR_AFTER = 3
# Spacing between bounding points; same margin from segment gap to nearest point
POINT_STEP = 0.02


def make_rough_data(x: np.ndarray, seed: int = 42) -> np.ndarray:
    """Sine with frequency low at the left and high at the right (chirp); no noise."""
    # Linear chirp: phase = 2*pi*(f0*x + 0.5*k*x^2) => frequency = f0 + k*x
    f0 = 1.2
    k = 2.5
    return np.sin(2 * np.pi * (f0 * x + 0.5 * k * x**2))


def get_near_boundary_points(
    x: np.ndarray, rough: np.ndarray, a: float, b: float
):
    """Return u(a), u(b), slopes u'(a), u'(b), and evenly spaced near-boundary (x, u) for plotting."""
    u_a = np.interp(a, x, rough)
    u_b = np.interp(b, x, rough)
    # Evenly placed before gap: same step between points; margin from gap = POINT_STEP
    x_left = np.linspace(a - N_NEAR_BEFORE * POINT_STEP, a - POINT_STEP, N_NEAR_BEFORE)
    u_left = np.interp(x_left, x, rough)
    # Evenly placed after gap: same step between points; margin from gap = POINT_STEP
    x_right = np.linspace(b + POINT_STEP, b + N_NEAR_AFTER * POINT_STEP, N_NEAR_AFTER)
    u_right = np.interp(x_right, x, rough)
    slope_a = np.polyfit(x_left, u_left, 1)[0]
    slope_b = np.polyfit(x_right, u_right, 1)[0]
    return u_a, u_b, slope_a, slope_b, (x_left, u_left, x_right, u_right)


def fill_one_gap_order1(u_a: float, u_b: float, x_seg: np.ndarray) -> np.ndarray:
    """u' = 0: constant."""
    return np.full_like(x_seg, (u_a + u_b) / 2.0)


def fill_one_gap_order2(u_a: float, u_b: float, x_seg: np.ndarray, a: float, b: float) -> np.ndarray:
    """u'' = 0: linear between u(a) and u(b)."""
    t = (x_seg - a) / (b - a)
    return u_a + (u_b - u_a) * t


def fill_one_gap_order3(
    u_a: float, u_b: float, slope_a: float, x_seg: np.ndarray, a: float, b: float
) -> np.ndarray:
    """u''' = 0: quadratic with u(a), u'(a), u(b)."""
    L = b - a
    # u(x) = u_a + slope_a*(x-a) + coef2*(x-a)^2;  u(b) = u_a + slope_a*L + coef2*L^2
    coef2 = (u_b - u_a - slope_a * L) / (L * L)
    return u_a + slope_a * (x_seg - a) + coef2 * (x_seg - a) ** 2


def fill_one_gap_order4(
    u_a: float, u_b: float, slope_a: float, slope_b: float, x_seg: np.ndarray, a: float, b: float
) -> np.ndarray:
    """u'''' = 0: cubic with u(a), u(b), u'(a), u'(b) — smooth blend at boundaries."""
    L = b - a
    if L <= 0:
        return np.full_like(x_seg, u_a)
    # u(x) = u_a + c*(x-a) + b2*(x-a)^2 + a3*(x-a)^3; c = u'(a) = slope_a
    # u(b)=u_b => b2*L^2 + a3*L^3 = u_b - u_a - slope_a*L = rhs1
    # u'(b)=slope_b => 2*b2*L + 3*a3*L^2 = slope_b - slope_a = rhs2
    c = slope_a
    rhs1 = u_b - u_a - c * L
    rhs2 = slope_b - c
    # a3 = (rhs2*L - 2*rhs1) / L^3,  b2 = (rhs2 - 3*a3*L^2) / (2*L)
    a3 = (rhs2 * L - 2 * rhs1) / (L**3)
    b2 = (rhs2 - 3 * a3 * L**2) / (2 * L)
    r = x_seg - a
    return u_a + c * r + b2 * r**2 + a3 * r**3


def main() -> None:
    n = 500
    x = np.linspace(0.0, 1.0, n)
    rough = make_rough_data(x)

    in_any_gap = np.zeros(n, dtype=bool)
    for a, b in GAPS:
        in_any_gap |= (x >= a) & (x <= b)

    boundary_x = []
    boundary_u = []
    near_x = []
    near_u = []

    out1 = rough.copy()
    out2 = rough.copy()
    out3 = rough.copy()
    out4 = rough.copy()

    for (a, b) in GAPS:
        mask = (x >= a) & (x <= b)
        x_seg = x[mask]
        u_a, u_b, slope_a, slope_b, (x_left, u_left, x_right, u_right) = get_near_boundary_points(x, rough, a, b)

        boundary_x.extend([a, b])
        boundary_u.extend([u_a, u_b])
        near_x.extend(x_left.tolist())
        near_u.extend(u_left.tolist())
        near_x.extend(x_right.tolist())
        near_u.extend(u_right.tolist())

        fill1 = fill_one_gap_order1(u_a, u_b, x_seg)
        fill2 = fill_one_gap_order2(u_a, u_b, x_seg, a, b)
        fill3 = fill_one_gap_order3(u_a, u_b, slope_a, x_seg, a, b)
        fill4 = fill_one_gap_order4(u_a, u_b, slope_a, slope_b, x_seg, a, b)

        out1[mask] = fill1
        out2[mask] = fill2
        out3[mask] = fill3
        out4[mask] = fill4

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    for a, b in GAPS:
        ax.axvspan(a, b, alpha=0.15, color="gray")
    ax.plot(x, out1, "C0--", linewidth=2, label="Order 1 (u'=0): constant")
    ax.plot(x, out2, "C1-.", linewidth=2, label="Order 2 (u''=0): linear")
    ax.plot(x, out3, "C2:", linewidth=2, label="Order 3 (u'''=0): quadratic (uses slope at left)")
    ax.plot(x, out4, "C3-", linewidth=2, label="Order 4 (u''''=0): cubic (uses slopes)")
    # Main function in black, drawn last with high zorder so it is never overridden by color cycle
    ax.plot(x, rough, color="#000000", linewidth=1.4, zorder=3, label="Main function (full)")
    for a, b in GAPS:
        m = (x >= a) & (x <= b)
        ax.plot(x[m], rough[m], color="#000000", linestyle=":", linewidth=1.4, zorder=3, label="Main function in holes" if (a, b) == GAPS[0] else None)
    if near_x:
        ax.scatter(near_x, near_u, color="orange", s=18, alpha=0.7, zorder=4, label="Near-boundary points (for dynamics)")
    ax.scatter(boundary_x, boundary_u, color="red", s=55, zorder=5, label="Gap boundaries")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title("1D inpainting: approximation from boundary + near-boundary dynamics")
    ax.legend(loc="upper right", fontsize=9)
    ax.text(0.02, 0.98, "Slopes u'(a), u'(b) estimated from points before/after each gap.\nOrder 3–4 blend with neighborhood; no offset.", transform=ax.transAxes, fontsize=8, verticalalignment="top")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = Path(__file__).resolve().parent / "biharmonic_1d_smoothing_demo.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.show()


if __name__ == "__main__":
    main()
