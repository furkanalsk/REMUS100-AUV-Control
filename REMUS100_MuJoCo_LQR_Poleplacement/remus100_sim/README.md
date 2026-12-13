# REMUS 100 – LQR and Pole Placement Control in MuJoCo

Simulation of the REMUS 100 autonomous underwater vehicle following a slalom path and a depth-change
mission with two state-feedback controllers: an LQR designed with Bryson's rule and a pole-placement
controller designed from time-domain specifications.

**Assumptions:** W = B, K_prop = 0, x_g = y_g = 0, cruise speed u0 = 1.8 m/s, input order [T δs δr].
**Colours:** δs (stern planes) YELLOW, δr (rudders) ORANGE.

## Files
| File | Content |
|---|---|
| `model_wb.py` | Nonlinear Prestero 6-DOF model (exact M⁻¹, RK4), equilibrium point, numerical Jacobian |
| `controller.py` | Linear model A, B, C = I₁₂, D = 0; LQR with Bryson's rule (`K_lqr`) and pole placement (`K_pp`) |
| `mission.py` | Slalom path (poles at x = 50, 70, 90 m) + 5 → 10 → 5 m depth change |
| `simulation.py` | Simulation, MuJoCo visualization, CSV and plot output |
| `compare.py` | Comparison plot and summary table of the two runs |
| `remus100_wb.xml`, `meshes/` | Scene and vehicle model |

## Installation
```bash
pip install -r requirements.txt
```

## Running both controllers side by side
```bash
# Terminal 1
python simulation.py --controller lqr
# Terminal 2
python simulation.py --controller pp
```
Two windows open and both run in real time, so the same moment can be watched side by side.
If the windows open on top of each other, drag one aside. Use `--speed 2` to run faster.
When the mission ends each run writes `result_lqr.csv / .png` or `result_pp.csv / .png`; then
`python compare.py` creates `comparison.png`.

Options:
- `--headless` – no window, only CSV and plot
- `--video file.mp4` – record a video (run with `MUJOCO_GL=egl`)
- `--K-file K.csv` – use a 3×12 gain saved in MATLAB with `writematrix(K,'K.csv')`
- `--noise` – add sensor noise
- `--current 0,0.1,0` – constant water current in NED [m/s]
- `--distance 5` – camera distance [m]

## How it works
- The vehicle motion is computed from the Prestero equations (the model that A and B were derived from) with
  RK4 at 200 Hz. MuJoCo provides the 3-D scene and the visualization: the position, attitude and fin angles
  are written to the MuJoCo model at every step.
- Control runs at 100 Hz: `U = U* − K (x − x* − r)` with U* = [5.2488 N, 0, 0] and x* the trim state.
- The references are consistent with the kinematics: ψ_ref = atan(dy/dx), r_ref = 1.8·curvature,
  θ_ref = −atan(dz/dx), y_ref, z_ref. The path curvature is continuous (C2), so the rudder command has no jumps.
- Actuator limits: fins ±13.6°, servo rate 60°/s; thrust 0 – 15.25 N.

## Results (headless run of this package)
| | LQR (Bryson) | Pole placement |
|---|---|---|
| Cross-track error max / rms [m] | 0.42 / 0.09 | 0.75 / 0.21 |
| Depth error max / rms [m] | 0.09 / 0.03 | 0.36 / 0.15 |
| δr max [°] / time saturated [%] | 13.6 / 3.8 | 13.6 / 0.7 |
| δs max [°] | 2.0 | 2.2 |
| Roll max [°] | 3.8 | 3.6 |
| Pitch max [°] | 11.8 | 12.3 |
| Closest distance to a slalom pole [m] | 1.68 | 1.56 |

## When the mission ends
The window stays open, the panel shows `[DONE]` and the results are saved at that moment; close the window
after comparing the final state of the two vehicles. If a window is closed early, the log up to that moment
is saved.

## Ubuntu note
If the window does not open from the VS Code (snap) terminal, run:
`env -i HOME=$HOME DISPLAY=$DISPLAY PATH=$PATH python simulation.py ...`
(`simulation.py` already removes the snap GTK variables.)
