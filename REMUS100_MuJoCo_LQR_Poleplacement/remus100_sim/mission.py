"""
Mission: slalom at 5 m depth past the reference poles, then a descent to 10 m and a climb back to 5 m.
The path is defined as a function of x (SNAME: x forward, y starboard, z down). Each function also returns derivatives.
"""
import numpy as np

POLE_Y = -3.0                                   # pole line (MuJoCo y = +3)
SLALOM_POLES = [50.0, 70.0, 90.0]
A_SL = 1.5                                      # lateral offset of the slalom from the pole line [m]
ENTRY, EXIT = (25.0, 40.0), (80.0, 95.0)        # blend-in / blend-out regions [m]
Z1, Z2 = 5.0, 10.0                              # depths [m]
DIVE, CLIMB = (120.0, 160.0), (200.0, 240.0)    # depth-change regions [m]
X_END = 275.0                                   # end of the mission [m]


def _ss(x, a, b):
    """C2 smooth step (6s^5 - 15s^4 + 10s^3): value, 1st and 2nd derivative. Curvature is continuous -> r_ref has no jumps."""
    s = np.clip((x - a) / (b - a), 0.0, 1.0); L = b - a
    return (6 * s**5 - 15 * s**4 + 10 * s**3, (30 * s**4 - 60 * s**3 + 30 * s**2) / L,
            (120 * s**3 - 180 * s**2 + 60 * s) / L**2)


def _lat(x):
    """y(x) = w(x) * (POLE_Y - A_SL sin(pi (x-45)/10)),  w: 0 -> 1 at the entry, 1 -> 0 at the exit (C2)."""
    x = np.atleast_1d(np.asarray(x, float))
    a, ap, app = _ss(x, *ENTRY); b, bp, bpp = _ss(x, *EXIT)
    w, wp, wpp = a - b, ap - bp, app - bpp
    k = np.pi / 10.0
    g = POLE_Y - A_SL * np.sin(k * (x - 45.0)); gp = -A_SL * k * np.cos(k * (x - 45.0)); gpp = A_SL * k**2 * np.sin(k * (x - 45.0))
    return w * g, wp * g + w * gp, wpp * g + 2 * wp * gp + w * gpp


def _smooth(x, a, b):
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * s), (0.5 * np.pi * np.sin(np.pi * s) / (b - a)) * ((x > a) & (x < b))


def ref_path(x):
    """For x: y, dy/dx, d2y/dx2, z, dz/dx (returns scalars for a scalar x)."""
    scalar = np.ndim(x) == 0
    y, yp, ypp = _lat(x)
    s1, d1 = _smooth(np.atleast_1d(x), *DIVE)
    s2, d2 = _smooth(np.atleast_1d(x), *CLIMB)
    z = Z1 + (Z2 - Z1) * (s1 - s2); zp = (Z2 - Z1) * (d1 - d2)
    out = (y, yp, ypp, z, zp)
    return tuple(float(o[0]) for o in out) if scalar else out


def phase(x):
    if x < ENTRY[0]:  return "straight run"
    if x < EXIT[1]:   return "slalom"
    if x < DIVE[0]:   return "straight run"
    if x < DIVE[1]:   return "descent to 10 m"
    if x < CLIMB[0]:  return "cruise at 10 m"
    if x < CLIMB[1]:  return "climb to 5 m"
    return "cruise at 5 m"
