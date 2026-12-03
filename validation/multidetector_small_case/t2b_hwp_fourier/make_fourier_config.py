"""T2b-HWP-Fourier: config for the check of 0f/2f/4f focal-plane HWP tables.

    python -I make_fourier_config.py CONFIG OUT_CONFIG

OUT_CONFIG is CONFIG plus a [t2b_hwp_fourier] table with two tables in the Patanchon
form of Scanvolver's docs/hwp_convolution.md, rows = outputs, IQUV:
    M_ij(eta) = M0f_ij + A2_ij cos(2 eta + phi2_ij) + A4_ij cos(4 eta + phi4_ij).
- "fourier": a non-ideal table chosen here. Every IQU entry has all three harmonics;
  the V row and column are zero except a constant VV (V = 0 on sky and beam).
- "fourier_rotating": the fixed matrix [t2b_hwp].mueller rotated by eta,
  R(-eta) M R(eta) with the Stokes rotation R(x) = [[1,0,0,0],[0,cos 2x,sin 2x,0],
  [0,-sin 2x,cos 2x,0],[0,0,0,1]], written in the same form by a numerical Fourier
  analysis on 64 angles. Harmonics other than 0, 2 and 4 must vanish and the table
  must reproduce the rotation at random angles, otherwise exit 1.
Also the cases, settings and tolerances of the check. The HWP speed, start angle,
time origin and offsets stay those of [t2b_hwp], so the T2b-HWP angles are reused.
"""
import sys
import tomllib
from pathlib import Path

import numpy as np

src, dst = map(Path, sys.argv[1:])
if dst.exists():
    raise SystemExit(f"refusing to overwrite {dst}")
text = src.read_text()
cfg = tomllib.loads(text)
if "t2b_hwp_fourier" in cfg:
    raise SystemExit("CONFIG already has [t2b_hwp_fourier]")

fourier = {
    "0f": [[0.97, 0.004, -0.003, 0.0],
           [0.006, 0.012, 0.005, 0.0],
           [-0.004, 0.003, -0.010, 0.0],
           [0.0, 0.0, 0.0, -0.9]],
    "2f_amplitude": [[0.020, 0.030, 0.025, 0.0],
                     [0.040, 0.015, 0.012, 0.0],
                     [0.035, 0.010, 0.018, 0.0],
                     [0.0, 0.0, 0.0, 0.0]],
    "2f_phase": [[0.3, -1.1, 2.0, 0.0],
                 [0.7, 1.9, -2.6, 0.0],
                 [-0.4, 2.8, -1.5, 0.0],
                 [0.0, 0.0, 0.0, 0.0]],
    "4f_amplitude": [[0.008, 0.012, 0.010, 0.0],
                     [0.015, 0.960, 0.955, 0.0],
                     [0.011, 0.950, 0.965, 0.0],
                     [0.0, 0.0, 0.0, 0.0]],
    "4f_phase": [[1.2, -0.6, 2.4, 0.0],
                 [-2.2, 0.02, -1.55, 0.0],
                 [0.9, -1.60, 3.12, 0.0],
                 [0.0, 0.0, 0.0, 0.0]],
}


def rot(x):
    c, s = np.cos(2 * x), np.sin(2 * x)
    r = np.zeros(np.shape(x) + (4, 4))
    r[..., 0, 0] = r[..., 3, 3] = 1.0
    r[..., 1, 1], r[..., 1, 2], r[..., 2, 1], r[..., 2, 2] = c, s, -s, c
    return r


def evaluate(t, eta):
    eta = np.asarray(eta)[..., None, None]
    return (np.array(t["0f"]) + np.array(t["2f_amplitude"]) * np.cos(2 * eta + np.array(t["2f_phase"]))
            + np.array(t["4f_amplitude"]) * np.cos(4 * eta + np.array(t["4f_phase"])))


m = np.array(cfg["t2b_hwp"]["mueller"], dtype=float)
n = 64
grid = 2 * np.pi * np.arange(n) / n
c = np.fft.rfft(rot(-grid) @ m @ rot(grid), axis=0) / n     # x = c0 + sum_h 2 Re(c_h e^{i h eta})
other = max(float(np.abs(c[k]).max()) for k in range(c.shape[0]) if k not in (0, 2, 4))
if other > 1e-14 or np.abs(c[0].imag).max() > 1e-14:
    raise SystemExit(f"rotated matrix has other harmonics: {other}")
rotating = {"0f": c[0].real}
for k in (2, 4):
    amplitude, phase = 2 * np.abs(c[k]), np.angle(c[k])
    tiny = amplitude < 1e-14
    amplitude[tiny], phase[tiny] = 0.0, 0.0
    rotating[f"{k}f_amplitude"], rotating[f"{k}f_phase"] = amplitude, phase
rotating["0f"][np.abs(rotating["0f"]) < 1e-14] = 0.0
probe = np.random.default_rng(7).uniform(0, 2 * np.pi, 1000)
reproduce = float(np.abs(evaluate(rotating, probe) - rot(-probe) @ m @ rot(probe)).max())
if reproduce > 1e-13:
    raise SystemExit(f"rotating table does not reproduce the rotation: {reproduce}")


def arr(x):
    return "[" + ",\n    ".join("[" + ", ".join(repr(float(v)) for v in row) + "]" for row in np.asarray(x)) + "]"


lines = [
    "",
    "[t2b_hwp_fourier]",
    "# T2b-HWP with 0f/2f/4f focal-plane tables (Claude, 2026-12-03), written by",
    "# make_fourier_config.py. M_ij(eta) = M0f_ij + A2_ij cos(2 eta + phi2_ij) + A4_ij cos(4 eta + phi4_ij),",
    "# rows = outputs, IQUV, in each detector's beam frame; eta and the offsets as in [t2b_hwp].",
    "# Cases: the non-ideal table, [t2b_hwp].mueller written as a table, and that matrix rotating.",
    'cases = ["fourier", "fourier_rotating", "mueller"]',
    "settings = [[8, 8], [12, 12], [16, 16]]     # [kappa, beta_order]; the last is the converged one",
    f"# fourier_rotating: numerical Fourier analysis of R(-eta) M R(eta); other harmonics {other:.1e},",
    f"# reproduces the rotation within {reproduce:.1e} at 1000 random angles.",
]
for name, t in (("fourier", fourier), ("fourier_rotating", rotating)):
    for key in ("0f", "2f_amplitude", "2f_phase", "4f_amplitude", "4f_phase"):
        lines.append(f"{name}_{key} = {arr(t[key])}")
lines += [
    "# Tolerances.",
    "rotation_self_check_max_rel = 1e-10   # reference: elementary-TOD sum of R(-eta) M R(eta) vs MuellerConvolver(M, alpha = eta)",
    "rotation_wrong_min = 1e-3             # the opposite rotation R(eta) M R(-eta) must differ by more",
    "table_formula_max_abs = 1e-13         # fourier_rotating formula vs R(-eta) M R(eta) at every sample",
    "floor_over_max = 1e-8                 # converged setting vs reference, max |dm| / max |m_ref|",
    "table_vs_rotating = 1e-10             # Scanvolver fourier_rotating vs mueller, same setting",
    "negative_control_min = 1e-3           # a wrong table in the reference must differ by more",
    "",
]
dst.write_text(text.rstrip("\n") + "\n" + "\n".join(lines))
print(f"wrote {dst}: other harmonics {other:.2e}, rotation reproduced within {reproduce:.2e}")
