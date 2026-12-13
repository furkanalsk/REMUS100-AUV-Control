"""
REMUS 100 - MuJoCo simulation: LQR (Bryson's rule) and pole-placement controllers.

Assumptions: W = B, K_prop = 0, x_g = y_g = 0, u0 = 1.8 m/s.
Equations of motion: Prestero 6-DOF (model_wb.py, RK4, 200 Hz) - A and B are the linearization of this model.
Controller: 100 Hz, U = U* - K (x - x* - r), all states are measured (C = I).
Fins: +-13.6 deg limit, servo rate 60 deg/s.  Colours: delta_s YELLOW, delta_r ORANGE.

To watch both controllers at the same time, use two terminals:
    python simulation.py --controller lqr
    python simulation.py --controller pp
Other uses:
    python simulation.py --controller lqr --headless            # no window: CSV + plot
    MUJOCO_GL=egl python simulation.py --controller pp --video pp.mp4
    python simulation.py --controller pp --K-file K_matlab.csv   # gain from MATLAB (rows T, ds, dr)
    python compare.py                                            # comparison plot of the two runs
Options: --speed 2 (time scaling), --noise (sensor noise), --current 0,0.1,0
"""
import os, sys, time, argparse, subprocess

# The VS Code (snap) terminal adds old GTK/GIO paths to the environment; the MuJoCo window may crash on start.
# Only variables that contain "snap" are cleaned (no effect in a normal terminal).
for _k in ("GTK_PATH", "GTK_EXE_PREFIX", "GTK_IM_MODULE_FILE", "GIO_MODULE_DIR", "GSETTINGS_SCHEMA_DIR",
           "LOCPATH", "GDK_PIXBUF_MODULE_FILE", "GDK_PIXBUF_MODULEDIR"):
    if "snap" in os.environ.get(_k, ""):
        os.environ.pop(_k, None)
if "snap" in os.environ.get("XDG_DATA_DIRS", ""):
    os.environ["XDG_DATA_DIRS"] = ":".join(p for p in os.environ["XDG_DATA_DIRS"].split(":") if "snap" not in p) \
        or "/usr/local/share:/usr/share"

import numpy as np
import mujoco
import model_wb as MW
import controller as KC
import mission as G

HERE = os.path.dirname(os.path.abspath(__file__))
D2R = np.pi / 180
DT_C, DT_P = 0.01, 0.005                    # control 100 Hz, physics 200 Hz
FIN_RATE = 60 * D2R                          # servo rate limit [rad/s]
T_MIN, T_MAX = 0.0, MW.TRIM_T + 10.0
SIG = np.array([0.01, 0.01, 0.01, 0.05 * D2R, 0.05 * D2R, 0.05 * D2R, 0.5, 0.5, 0.02, 0.2 * D2R, 0.2 * D2R, 0.5 * D2R])
NAMES = {"lqr": "LQR (Bryson)", "pp": "Pole placement"}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ============================================================== controller
class Controller:
    def __init__(self, K):
        self.K = K
        self.Xs, self.Us = MW.trim()
        self.r = np.zeros(12)

    def reference(self, x_abs):
        yr, yp, ypp, zr, zp = G.ref_path(x_abs)
        r = np.zeros(12)
        r[5] = MW.U0 * ypp / (1 + yp ** 2) ** 1.5          # turn rate (path curvature)
        r[7] = yr                                          # lateral position
        r[8] = zr - MW.Z0                                  # depth
        r[10] = -np.arctan(zp)                             # pitch for the descent / climb slope
        r[11] = np.arctan(yp)                              # path tangent heading
        return r

    def __call__(self, t, y):
        xs = self.Xs.copy(); xs[6] = MW.U0 * t             # x* = 1.8 t
        self.r = self.reference(y[6])
        e = y - xs - self.r; e[11] = wrap(e[11])
        return self.Us - self.K @ e


# ============================================================== vehicle (physics + fin servos)
class Vehicle:
    def __init__(self, current=None):
        self.X, U = MW.trim()
        self.fin = np.zeros(2)                             # actual fin angles [ds, dr]
        self.T = U[0]
        self.current = current
        self.prop = 0.0

    def step(self, Ucmd):
        T = float(np.clip(Ucmd[0], T_MIN, T_MAX))
        target = np.clip(Ucmd[1:], -MW.DSMAX, MW.DSMAX)
        self.fin += np.clip(target - self.fin, -FIN_RATE * DT_C, FIN_RATE * DT_C)   # servo rate limit
        self.T = T
        for _ in range(int(round(DT_C / DT_P))):
            self.X = MW.rk4(self.X, np.array([T, self.fin[0], self.fin[1]]), DT_P, self.current)
        self.prop += 30.0 * DT_C * np.sqrt(max(T, 0))
        return np.array([T, self.fin[0], self.fin[1]])


# ============================================================== MuJoCo scene
def ned_to_mj(p):
    return np.array([p[0], -p[1], -p[2]])


class Scene:
    TT = np.diag([1.0, -1.0, -1.0])

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "remus100_wb.xml"))
        self.d = mujoco.MjData(self.m)
        self.bid = self.m.body("remus100").id
        j = lambda n: self.m.joint(n).qposadr[0]
        self.q_ep, self.q_es = j("elevator_port"), j("elevator_starboard")
        self.q_ru, self.q_rl = j("rudder_upper"), j("rudder_lower")
        self.q_pr = j("prop_spin")
        xs = np.arange(0.0, G.X_END + 0.1, 1.5)
        yr, _, _, zr, _ = G.ref_path(xs)
        self.ref_pts = [ned_to_mj((a, b, c)) for a, b, c in zip(xs, yr, zr)]

    def update(self, vehicle):
        X = vehicle.X
        R = self.TT @ MW.J1(X[9:12]) @ self.TT               # NED body -> MuJoCo body
        quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.flatten())
        self.d.qpos[0:3] = ned_to_mj(X[6:9]); self.d.qpos[3:7] = quat
        ds, dr = vehicle.fin
        self.d.qpos[self.q_ep], self.d.qpos[self.q_es] = ds, -ds   # YELLOW: trailing edge down = +ds
        self.d.qpos[self.q_ru], self.d.qpos[self.q_rl] = dr, -dr   # ORANGE: trailing edge to port = +dr
        self.d.qpos[self.q_pr] = vehicle.prop
        mujoco.mj_forward(self.m, self.d)

    @staticmethod
    def _capsule(scn, p0, p1, rgba, w):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(p0, float), np.asarray(p1, float))
        scn.ngeom += 1

    def draw(self, scn, trail):
        for a, b in zip(self.ref_pts[:-1], self.ref_pts[1:]):
            self._capsule(scn, a, b, (0.1, 0.9, 1.0, 0.85), 0.025)          # reference path: cyan
        for xp in G.SLALOM_POLES:
            self._capsule(scn, (xp, -G.POLE_Y, -6.0), (xp, -G.POLE_Y, -4.0), (0.9, 0.1, 0.1, 1), 0.07)
        for a, b in zip(trail[:-1], trail[1:]):
            self._capsule(scn, a, b, (0.2, 1.0, 0.2, 0.9), 0.02)            # travelled path: green


def panel(name, t, X, U, kc):
    yr, zr = kc.r[7], kc.r[8] + MW.Z0
    left = ("Controller\nTime\nPhase\nx\ny (ref)\nDepth (ref)\nHeading (ref)\nRoll / Pitch\n"
            "delta_s  [YELLOW]\ndelta_r  [ORANGE]\nThrust")
    right = (f"{name}\n{t:6.1f} s\n{G.phase(X[6])}\n{X[6]:6.1f} m\n{X[7]:+5.2f} ({yr:+5.2f}) m\n"
             f"{X[8]:5.2f} ({zr:5.2f}) m\n{np.degrees(X[11]):+6.1f} ({np.degrees(kc.r[11]):+6.1f}) deg\n"
             f"{np.degrees(X[9]):+5.1f} / {np.degrees(X[10]):+5.1f} deg\n{np.degrees(U[1]):+6.1f} deg\n"
             f"{np.degrees(U[2]):+6.1f} deg\n{U[0]:5.2f} N")
    return left, right


# ============================================================== main loop
def run(a):
    K = KC.gain(a.controller, a.K_file)
    name = NAMES[a.controller] + (" (K from file)" if a.K_file else "")
    print(f"{name}\nK =\n{np.round(K, 4)}\nclosed-loop poles: {np.round(np.sort_complex(np.linalg.eigvals(KC.A - KC.B @ K)), 3)}")
    current = [float(s) for s in a.current.split(",")] if a.current else None
    vehicle, kc, scene = Vehicle(current), Controller(K), Scene()
    rng = np.random.default_rng(a.seed)
    log, trail = [], []
    st = dict(t=0.0, k=0, U=np.array([MW.TRIM_T, 0, 0]))

    def tick():
        y = vehicle.X.copy()
        if a.noise:
            y = y + SIG * rng.standard_normal(12)
        Ucmd = kc(st["t"], y)
        st["U"] = vehicle.step(Ucmd)
        if st["k"] % 50 == 0:
            trail.append(ned_to_mj(vehicle.X[6:9]))
        log.append(np.concatenate([[st["t"]], vehicle.X, kc.r, Ucmd, st["U"]]))
        st["t"] += DT_C; st["k"] += 1
        if st["k"] % 100 == 0 and not a.quiet:
            X = vehicle.X
            print(f"\r[{a.controller}] t={st['t']:6.1f}s  x={X[6]:6.1f}  y={X[7]:+5.2f}({kc.r[7]:+5.2f})  "
                  f"z={X[8]:5.2f}({kc.r[8] + MW.Z0:5.2f})  ds={np.degrees(st['U'][1]):+5.1f}  "
                  f"dr={np.degrees(st['U'][2]):+5.1f}  T={st['U'][0]:4.1f}   ", end="", flush=True)

    finished = lambda: vehicle.X[6] >= G.X_END or st["t"] > a.duration

    if a.video:
        W_, H_ = 1280, 720
        r = mujoco.Renderer(scene.m, H_, W_)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = scene.bid
        cam.distance, cam.elevation, cam.azimuth = a.distance, -30, 25
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 19)
        except Exception:
            font = ImageFont.load_default()
        proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W_}x{H_}", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                 "yuv420p", "-crf", "23", "-preset", "veryfast", a.video], stdin=subprocess.PIPE)
        next_frame = 0.0
        while not finished():
            tick()
            if st["t"] >= next_frame:
                next_frame += a.speed / 25
                scene.update(vehicle); r.update_scene(scene.d, cam); scene.draw(r.scene, trail)
                img = Image.fromarray(r.render()); dr_ = ImageDraw.Draw(img)
                left, right = panel(name, st["t"], vehicle.X, st["U"], kc)
                dr_.rectangle([8, 8, 560, 268], fill=(0, 0, 0))
                dr_.multiline_text((16, 14), left, fill=(255, 255, 255), font=font, spacing=3)
                dr_.multiline_text((250, 14), right, fill=(255, 255, 255), font=font, spacing=3)
                # fin indicators
                for i, (lab, col, val) in enumerate([("ds", (255, 230, 0), st["U"][1]), ("dr", (255, 115, 0), st["U"][2])]):
                    y0 = H_ - 90 + i * 40; x0 = 120
                    dr_.text((16, y0 - 4), lab, fill=col, font=font)
                    dr_.rectangle([x0, y0, x0 + 400, y0 + 20], outline=(200, 200, 200))
                    dr_.line([x0 + 200, y0, x0 + 200, y0 + 20], fill=(200, 200, 200))
                    w = int(200 * val / MW.DSMAX)
                    dr_.rectangle([x0 + 200 + min(0, w), y0 + 3, x0 + 200 + max(0, w), y0 + 17], fill=col)
                dr_.text((560, H_ - 30), "cyan: reference  green: path  red: slalom",
                         fill=(255, 255, 255), font=font)
                proc.stdin.write(np.asarray(img).tobytes())
        proc.stdin.close(); proc.wait()
        print("\nvideo:", a.video)
    elif a.headless:
        while not finished():
            tick()
    else:
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(scene.m, scene.d, show_left_ui=False, show_right_ui=False) as v:
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = scene.bid
            v.cam.distance, v.cam.elevation, v.cam.azimuth = a.distance, -30, 25
            t0 = time.time(); saved = False
            while v.is_running():
                frame = time.time()
                if not finished():
                    # keep the simulation on wall-clock time (stays real-time however long drawing takes)
                    target = (frame - t0) * a.speed
                    n = 0
                    while st["t"] < target and not finished() and n < 300:
                        tick(); n += 1
                    if n == 300:                                   # computer cannot keep up: accept the lag
                        t0 = frame - st["t"] / a.speed
                elif not saved:
                    print("\nMISSION COMPLETE - you can close the window")
                    save(np.array(log), a); saved = True           # save while the window is open
                with v.lock():
                    scene.update(vehicle)
                    v.user_scn.ngeom = 0
                    scene.draw(v.user_scn, trail)
                # set_texts waits for the viewer lock itself: calling it INSIDE v.lock() freezes the window
                # ("not responding / force quit"). It is therefore called OUTSIDE the lock.
                if hasattr(v, "set_texts"):
                    left, right = panel(name + ("  [DONE]" if saved else ""), st["t"], vehicle.X, st["U"], kc)
                    v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right))
                v.sync()
                time.sleep(max(0.0, 1 / 30 - (time.time() - frame)))  # ~30 frames/s, let the window breathe
            if not saved and log:
                save(np.array(log), a)                             # also save if the window was closed early
        return None
    print()
    return np.array(log)


# ============================================================== logging + summary
COLS = (["t"] + [f"x_{n}" for n in "u v w p q r x y z phi theta psi".split()]
        + [f"r_{n}" for n in "u v w p q r x y z phi theta psi".split()]
        + ["T_cmd", "ds_cmd", "dr_cmd", "T", "ds", "dr"])
CI = {c: i for i, c in enumerate(COLS)}


def summary(L):
    c = lambda n: L[:, CI[n]]
    x, y, z = c("x_x"), c("x_y"), c("x_z")
    yr, _, _, zr, _ = G.ref_path(x)
    poles = []
    for xp in G.SLALOM_POLES:
        if x.max() >= xp:
            i = np.argmin(abs(x - xp)); poles.append(np.hypot(x[i] - xp, y[i] - G.POLE_Y))
    sat = lambda s: 100 * np.mean(np.abs(c(s)) >= MW.DSMAX - 1e-6)
    return dict(duration=L[-1, 0], cross_max=np.max(abs(y - yr)), cross_rms=np.sqrt(np.mean((y - yr) ** 2)),
                depth_max=np.max(abs(z - zr)), depth_rms=np.sqrt(np.mean((z - zr) ** 2)),
                pole_dist=poles, ds_max=np.degrees(np.max(abs(c("ds")))), dr_max=np.degrees(np.max(abs(c("dr")))),
                ds_sat=sat("ds"), dr_sat=sat("dr"),
                roll_max=np.degrees(np.max(abs(c("x_phi")))), pitch_max=np.degrees(np.max(abs(c("x_theta")))),
                T_mean=np.mean(c("T")))


def plot(L, name, fname):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = lambda n: L[:, CI[n]]
    xs = np.linspace(0, G.X_END, 1500); yr, _, _, zr, _ = G.ref_path(xs)
    fig, ax = plt.subplots(4, 1, figsize=(13, 13), gridspec_kw=dict(height_ratios=[1.3, 1, 1, 1]))
    a = ax[0]
    a.plot(xs, yr, "c-", lw=2.2, label="reference path"); a.plot(c("x_x"), c("x_y"), "g-", lw=1.5, label="travelled path")
    pol = np.arange(0, 300, 10.0); a.plot(pol, np.full_like(pol, G.POLE_Y), "o", color="0.5", ms=4, label="poles")
    a.plot(G.SLALOM_POLES, [G.POLE_Y] * len(G.SLALOM_POLES), "ro", ms=7, label="slalom poles")
    a.set_xlim(0, G.X_END); a.invert_yaxis(); a.set_ylabel("y [m]"); a.set_title(f"{name} - top view"); a.legend(fontsize=8, ncol=4)
    a = ax[1]
    a.plot(xs, zr, "c-", lw=2.2, label="reference"); a.plot(c("x_x"), c("x_z"), "g-", lw=1.5, label="actual")
    a.invert_yaxis(); a.set_xlim(0, G.X_END); a.set_xlabel("x [m]"); a.set_ylabel("depth [m]"); a.legend(fontsize=8)
    a = ax[2]
    a.plot(c("t"), np.degrees(c("ds")), color="#e6c800", lw=1.4, label=r"$\delta_s$ (yellow)")
    a.plot(c("t"), np.degrees(c("dr")), color="#ff7300", lw=1.4, label=r"$\delta_r$ (orange)")
    a.axhline(13.6, color="r", ls="--", lw=0.8); a.axhline(-13.6, color="r", ls="--", lw=0.8)
    a.set_ylabel("fin [deg]"); a.legend(fontsize=8)
    a = ax[3]
    a.plot(c("t"), np.degrees(c("x_phi")), label="roll φ"); a.plot(c("t"), np.degrees(c("x_theta")), label="pitch θ")
    a.plot(c("t"), c("T") - MW.TRIM_T, label="ΔT [N]"); a.set_xlabel("t [s]"); a.legend(fontsize=8)
    for a in ax: a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fname, dpi=110); plt.close(fig)


def save(L, a):
    out = os.path.join(HERE, f"result_{a.controller}")
    np.savetxt(out + ".csv", L, delimiter=",", header=",".join(COLS), comments="", fmt="%.6g")
    plot(L, NAMES[a.controller], out + ".png")
    o = summary(L)
    print(f"duration {o['duration']:.0f} s | cross-track error max {o['cross_max']:.2f} m, rms {o['cross_rms']:.2f} m | "
          f"depth error max {o['depth_max']:.2f} m, rms {o['depth_rms']:.2f} m")
    print("closest distance to each slalom pole [m]:", np.round(o["pole_dist"], 2))
    print(f"fin max: ds {o['ds_max']:.1f} deg (saturated {o['ds_sat']:.1f} %), dr {o['dr_max']:.1f} deg (saturated {o['dr_sat']:.1f} %) | "
          f"roll max {o['roll_max']:.1f} deg, pitch max {o['pitch_max']:.1f} deg | mean thrust {o['T_mean']:.2f} N")
    print("saved:", out + ".csv", out + ".png", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="REMUS 100 MuJoCo simulation (LQR / pole placement)")
    p.add_argument("--controller", choices=["lqr", "pp"], default="lqr")
    p.add_argument("--K-file", type=str, default="", help="3x12 gain from a CSV file (rows T, ds, dr)")
    p.add_argument("--headless", action="store_true", help="no window, only CSV and plot")
    p.add_argument("--video", type=str, default="", help="record an mp4 video (use MUJOCO_GL=egl)")
    p.add_argument("--speed", type=float, default=1.0, help="time scaling (window and video)")
    p.add_argument("--distance", type=float, default=7.0, help="camera distance [m]")
    p.add_argument("--duration", type=float, default=400.0, help="maximum simulation time [s]")
    p.add_argument("--noise", action="store_true", help="add sensor noise")
    p.add_argument("--current", type=str, default="", help="water current in NED [m/s], e.g. 0,0.1,0")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--quiet", action="store_true", help="no status line in the terminal")
    a = p.parse_args()
    L = run(a)
    if L is not None:
        save(L, a)
