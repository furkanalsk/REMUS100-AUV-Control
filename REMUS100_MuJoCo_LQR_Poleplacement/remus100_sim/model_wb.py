"""
REMUS 100 - nonlinear six-degree-of-freedom model (Prestero equations).

Assumptions:  W = B,  K_prop = 0,  x_g = y_g = 0   (coefficients from Prestero, Tables B.1 / B.2)
State : X = [u v w p q r  x y z phi theta psi]   (SNAME / NED: x forward, y starboard, z down)
Input : U = [T  ds  dr]   (thrust [N], stern planes [rad], rudder [rad])

Left-hand side  M * nu_dot = f(nu, eta, U)   ->   nu_dot = M^-1 f   (exact solution; the model A and B come from)
Kinematics      eta_dot = J(eta) nu
"""
import numpy as np

# ---------------------------------------------------------------- parameters
m, W, Bk = 30.48, 299.0, 299.0          # W = B
zg = 0.0196                              # xg = yg = 0
Ixx, Iyy, Izz = 0.177, 3.45, 3.45
U0 = 1.8                                 # cruise speed [m/s]
Z0 = 5.0                                 # nominal depth [m]

Xuu, Xud, Xwq, Xqq, Xvr, Xrr = -1.62, -0.93, -35.5, -1.93, 35.5, -1.93
Yvv, Yrr, Yuv, Yvd, Yrd, Yur, Ywp, Ypq, Yuudr = -1310.0, 0.632, -28.6, -35.5, 1.93, 5.22, 35.5, 1.93, 9.64
Zww, Zqq, Zuw, Zwd, Zqd, Zuq, Zvp, Zrp, Zuuds = -131.0, -0.632, -28.6, -35.5, -1.93, -5.22, -35.5, 1.93, -9.64
Kpp, Kpd, Kprop = -0.130, -0.0704, 0.0                                   # K_prop = 0
Mww, Mqq, Muw, Mwd, Mqd, Muq, Mvp, Mrp, Muuds = 3.18, -188.0, 24.0, -1.93, -4.88, -2.0, -1.93, 4.86, -6.15
Nvv, Nrr, Nuv, Nvd, Nrd, Nur, Nwp, Npq, Nuudr = -3.18, -94.0, -24.0, 1.93, -4.88, -2.0, -1.93, -4.86, -6.15

mzg, zgW = m * zg, zg * W

# mass matrix (left-hand side):  [u v w p q r]
M = np.array([
    [m - Xud, 0,        0,        0,         mzg,       0        ],
    [0,       m - Yvd,  0,        -mzg,      0,         -Yrd     ],
    [0,       0,        m - Zwd,  0,         -Zqd,      0        ],
    [0,       -mzg,     0,        Ixx - Kpd, 0,         0        ],
    [mzg,     0,        -Mwd,     0,         Iyy - Mqd, 0        ],
    [0,       -Nvd,     0,        0,         0,         Izz - Nrd]])
Minv = np.linalg.inv(M)

DSMAX = np.radians(13.6)                 # fin deflection limit [rad]
TRIM_T = -Xuu * U0 * abs(U0)             # trim thrust, 5.2488 N


def f_rhs(nu, eta, Uin, current=None):
    """Right-hand sides f_X ... f_N (hydrodynamic terms use the velocity relative to the water)."""
    u, v, w, p, q, r = nu
    phi, th = eta[3], eta[4]
    if current is not None:              # current (earth frame) -> body frame
        vc = J1(eta[3:]).T @ np.asarray(current)
        u, v, w = u - vc[0], v - vc[1], w - vc[2]
    T, ds, dr = Uin
    sth, cth, sph, cph = np.sin(th), np.cos(th), np.sin(phi), np.cos(phi)
    fX = (Xuu * u * abs(u) + (Xwq - m) * w * q + Xqq * q * q + (Xvr + m) * v * r + Xrr * r * r
          - mzg * p * r + T)
    fY = (Yvv * v * abs(v) + Yrr * r * abs(r) + (Yur - m) * u * r + (Ywp + m) * w * p + Ypq * p * q
          + Yuv * u * v + mzg * q * r + Yuudr * u * u * dr)
    fZ = (Zww * w * abs(w) + Zqq * q * abs(q) + (Zuq + m) * u * q + (Zvp - m) * v * p + Zrp * r * p
          + Zuw * u * w + mzg * (p * p + q * q) + Zuuds * u * u * ds)
    fK = (-zgW * cth * sph + Kpp * p * abs(p) - (Izz - Iyy) * q * r - mzg * (w * p - u * r) + Kprop)
    fM = (-zgW * sth + Mww * w * abs(w) + Mqq * q * abs(q) + Muq * u * q + Mvp * v * p
          + (Mrp - (Ixx - Izz)) * r * p + mzg * (v * r - w * q) + Muw * u * w + Muuds * u * u * ds)
    fN = (Nvv * v * abs(v) + Nrr * r * abs(r) + Nur * u * r + Nwp * w * p
          + (Npq - (Iyy - Ixx)) * p * q + Nuv * u * v + Nuudr * u * u * dr)
    return np.array([fX, fY, fZ, fK, fM, fN])


def J1(ang):
    """Rotation from body to earth (NED) frame."""
    phi, th, psi = ang
    c, s = np.cos, np.sin
    return np.array([
        [c(psi) * c(th), c(psi) * s(th) * s(phi) - s(psi) * c(phi), c(psi) * s(th) * c(phi) + s(psi) * s(phi)],
        [s(psi) * c(th), s(psi) * s(th) * s(phi) + c(psi) * c(phi), s(psi) * s(th) * c(phi) - c(psi) * s(phi)],
        [-s(th),         c(th) * s(phi),                            c(th) * c(phi)]])


def J2(ang):
    """Transformation from body angular rates to Euler angle rates."""
    phi, th, _ = ang
    c, s, t = np.cos, np.sin, np.tan
    return np.array([[1, s(phi) * t(th), c(phi) * t(th)],
                     [0, c(phi),         -s(phi)],
                     [0, s(phi) / c(th),  c(phi) / c(th)]])


def F(X, Uin, current=None):
    nu, eta = X[:6], X[6:]
    nu_dot = Minv @ f_rhs(nu, eta, Uin, current)
    eta_dot = np.concatenate([J1(eta[3:]) @ nu[:3], J2(eta[3:]) @ nu[3:]])
    return np.concatenate([nu_dot, eta_dot])


def rk4(X, Uin, h, current=None):
    k1 = F(X, Uin, current); k2 = F(X + h / 2 * k1, Uin, current)
    k3 = F(X + h / 2 * k2, Uin, current); k4 = F(X + h * k3, Uin, current)
    return X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def trim():
    """Equilibrium point: straight, level cruise at U0 and depth Z0."""
    X = np.zeros(12); X[0] = U0; X[8] = Z0
    return X, np.array([TRIM_T, 0.0, 0.0])


def jacobian(Xs, Us, e=1e-6):
    """Numerical linearization (central differences): A = dF/dX, B = dF/dU."""
    A = np.array([(F(Xs + e * np.eye(12)[i], Us) - F(Xs - e * np.eye(12)[i], Us)) / (2 * e) for i in range(12)]).T
    B = np.array([(F(Xs, Us + e * np.eye(3)[i]) - F(Xs, Us - e * np.eye(3)[i])) / (2 * e) for i in range(3)]).T
    return A, B


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True, linewidth=200)
    Xs, Us = trim()
    print("Trim derivatives (should be ~0 except x_dot = 1.8):", np.round(F(Xs, Us), 8))
    A, B = jacobian(Xs, Us)
    print("A =\n", A); print("B =\n", B)
