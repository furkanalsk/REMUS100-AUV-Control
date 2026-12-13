"""
LQR (Bryson's rule) and pole-placement controllers.
A, B: final linear model (exact solution, Jacobian; W = B, xg = yg = 0, Kprop = 0, u0 = 1.8 m/s)
States: [u v w p q r x y z phi theta psi]     Inputs: [T ds dr]

Control law:   U = U* - K (x - x* - r)
  x*  : equilibrium point (u = 1.8, z = z0, everything else 0; x* = 1.8 t)
  r   : reference deviation from the path (y_ref, z_ref, psi_ref, theta_ref, r_ref)
"""
import math
import numpy as np
import scipy.linalg as sl
from scipy.signal import place_poles

D2R = np.pi / 180

A = np.array([
    [-0.18593, 0,        -0.10291, 0,  0.01135, 0,        0, 0, 0,   0,        0.01349, 0  ],
    [ 0,      -0.95941,   0,       0,  0,      -0.68194,  0, 0, 0,  -0.22080,  0,       0  ],
    [-0.00039, 0,        -0.93851, 0,  0.70657, 0,        0, 0, 0,   0,        0.02075, 0  ],
    [ 0,      -2.31674,   0,       0,  0,       2.69984,  0, 0, 0, -24.22114,  0,       0  ],
    [ 0.01343, 0,         5.41090, 0, -0.59669, 0,        0, 0, 0,   0,       -0.70930, 0  ],
    [ 0,      -5.40836,   0,       0,  0,      -0.59017,  0, 0, 0,  -0.05116,  0,       0  ],
    [ 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,    0  ],
    [ 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,    1.8],
    [ 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, -1.8, 0  ],
    [ 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,    0  ],
    [ 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,    0  ],
    [ 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,    0  ]])
B = np.zeros((12, 3))
B[:6] = [[ 0.03188,  0.04377,  0      ],
         [ 0,        0,        0.41530],
         [ 0.00007, -0.40607,  0      ],
         [ 0,        0,        1.00285],
         [-0.00230, -2.30113,  0      ],
         [ 0,        0,       -2.29585]]
C = np.eye(12)
D = np.zeros((12, 3))

# ---------------------------------------------------------------- LQR: Bryson's rule
#   Q_ii = 1 / x_max^2,  R_jj = 1 / u_max^2   (x_max: largest acceptable deviation of that state)
#                 u      v     w     p         q         r         x    y     z     phi       theta    psi
X_MAX = np.array([0.25,  0.4,  0.25, 30 * D2R, 15 * D2R, 10 * D2R, 1.0, 0.10, 0.15, 25 * D2R, 4 * D2R, 3 * D2R])
#                 T [N]  ds          dr
U_MAX = np.array([12,    13.6 * D2R, 13.6 * D2R])
# Reasons for the main choices:
#   theta 4 deg     : depth changes through pitch (z_dot = w - u0*theta); tight pitch tracking makes the
#                     stern planes act earlier, so the vehicle settles at the commanded depth quickly.
#   z     0.15 m    : depth error is expensive (below 0.05 m the stern planes saturate in a 1 m step
#                     and the vehicle becomes unstable, so 0.15 m was chosen).
#   psi   3 deg     : the heading reference is tracked tightly; less lag and overshoot in turns.
#   y     0.10 m    : cross-track error is expensive.
#   ds, dr 13.6 deg : R follows the real fin limit, so the controller can use the full fin range.


def K_lqr():
    Q = np.diag(1 / X_MAX ** 2); R = np.diag(1 / U_MAX ** 2)
    P = sl.solve_continuous_are(A, B, Q, R)
    return np.linalg.solve(R, B.T @ P)


# ---------------------------------------------------------------- pole placement
ts_req    = 12.0   # requirement: 2 % settling time <= 12 s
OS_req    = 5.0    # requirement: overshoot <= 5 %
ts_design = 8.0    # design value (margin for the nearby non-dominant poles)

_ln_os = math.log(OS_req / 100)
zeta  = -_ln_os / math.sqrt(math.pi ** 2 + _ln_os ** 2)   # 0.690
sigma = -4 / ts_design                                     # -0.5
wn    = abs(sigma) / zeta                                  # 0.725 rad/s
wd    = wn * math.sqrt(1 - zeta ** 2)                      # 0.524 rad/s

P_POLES = np.array([
    complex(sigma,  wd), complex(sigma, -wd),     # dominant pair (+0.267 and one pole at the origin)
    -1.2, -0.8,                                   # unstable poles mirrored (+1.192, +0.797)
    -0.6, -0.7, -0.9,                             # poles at the origin (left of the dominant pair)
    -0.65,                                        # surge pole (-0.186 -> -0.65)
    -2.5997, -2.7228,                             # already stable poles (kept)
    complex(-1.5,  4.7), complex(-1.5, -4.7)      # roll (zeta = 0.30)
])


def K_pp():
    return place_poles(A, B, P_POLES, method="YT", maxiter=1000).gain_matrix


def gain(name, file=""):
    """Return the 3x12 gain: 'lqr' or 'pp', or load it from a CSV file (rows: T, ds, dr)."""
    if file:
        K = np.loadtxt(file, delimiter=",")
        assert K.shape == (3, 12), "K must be 3x12 (rows: T, ds, dr)"
        return K
    return K_lqr() if name == "lqr" else K_pp()


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    for name in ["lqr", "pp"]:
        K = gain(name)
        cl = np.sort_complex(np.linalg.eigvals(A - B @ K))
        print(f"== {name}\nK =\n{K}\nclosed-loop poles: {np.round(cl, 3)}\ndamping: {np.round(-cl.real / np.abs(cl), 3)}")
