"""Comparison plot and summary table of the two runs (result_lqr.csv, result_pp.csv).
Usage:  python compare.py      (run both simulations first)"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mission as G, model_wb as MW
from simulation import CI, summary

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for k, name, color in (("lqr", "LQR (Bryson)", "tab:blue"), ("pp", "Pole placement", "tab:red")):
    f = os.path.join(HERE, f"result_{k}.csv")
    if os.path.exists(f):
        R[k] = (np.loadtxt(f, delimiter=",", skiprows=1), name, color)
if not R:
    raise SystemExit("run first:  python simulation.py --controller lqr --headless  and  --controller pp --headless")

xs = np.linspace(0, G.X_END, 1500); yr, _, _, zr, _ = G.ref_path(xs)
fig, ax = plt.subplots(5, 1, figsize=(13, 16))
ax[0].plot(xs, yr, "k--", lw=1.5, label="reference")
ax[0].plot(G.SLALOM_POLES, [G.POLE_Y] * len(G.SLALOM_POLES), "o", color="0.4", ms=7, label="slalom poles")
ax[1].plot(xs, zr, "k--", lw=1.5, label="reference")
for k, (L, name, c) in R.items():
    x = L[:, CI["x_x"]]; t = L[:, 0]
    ax[0].plot(x, L[:, CI["x_y"]], color=c, label=name)
    ax[1].plot(x, L[:, CI["x_z"]], color=c, label=name)
    ax[2].plot(t, np.degrees(L[:, CI["ds"]]), color=c, label=f"{name} δs")
    ax[3].plot(t, np.degrees(L[:, CI["dr"]]), color=c, label=f"{name} δr")
    ax[4].plot(t, np.degrees(L[:, CI["x_phi"]]), color=c, label=f"{name} roll")
ax[0].invert_yaxis(); ax[0].set_ylabel("y [m]"); ax[0].set_title("Top view")
ax[1].invert_yaxis(); ax[1].set_ylabel("depth [m]"); ax[1].set_xlabel("x [m]")
ax[2].set_ylabel("δs [deg]"); ax[3].set_ylabel("δr [deg]"); ax[4].set_ylabel("roll [deg]"); ax[4].set_xlabel("t [s]")
for a in ax[2:4]:
    a.axhline(13.6, color="k", ls=":", lw=0.8); a.axhline(-13.6, color="k", ls=":", lw=0.8)
for a in ax:
    a.grid(alpha=0.3); a.legend(fontsize=8, ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "comparison.png"), dpi=110)

rows = [("cross-track error max [m]", "cross_max", 2), ("cross-track error rms [m]", "cross_rms", 2),
        ("depth error max [m]", "depth_max", 2), ("depth error rms [m]", "depth_rms", 2),
        ("δs max [deg]", "ds_max", 1), ("δr max [deg]", "dr_max", 1), ("δr saturated [%]", "dr_sat", 1),
        ("roll max [deg]", "roll_max", 1), ("pitch max [deg]", "pitch_max", 1), ("mean thrust [N]", "T_mean", 2)]
O = {k: summary(v[0]) for k, v in R.items()}
print(f"{'':28s}" + "".join(f"{R[k][1]:>22s}" for k in O))
for lab, key, d in rows:
    print(f"{lab:28s}" + "".join(f"{O[k][key]:>22.{d}f}" for k in O))
print(f"{'closest to a pole [m]':28s}" + "".join(f"{min(O[k]['pole_dist']):>22.2f}" for k in O))
print("plot: comparison.png")
