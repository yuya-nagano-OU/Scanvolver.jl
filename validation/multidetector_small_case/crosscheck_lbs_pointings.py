"""Compare Falcons pointings with litebird_sim for the small-case detectors.

    python -I crosscheck_lbs_pointings.py config.toml INPUT_DIR

Reads crosscheck_falcons_{interp,exact}_<name>.h5 written by generate_pointings.jl,
generates the same first day with litebird_sim (same attitude step), and writes
crosscheck_pointings.json next to the inputs. Two numbers per detector:
  falcons_interp_vs_lbs: same algorithm, should be at rounding level;
  falcons_exact_vs_interp: the attitude-interpolation error of the litebird_sim mode.
"""

import json
import sys
import tomllib
from pathlib import Path

import h5py
import litebird_sim as lbs
import numpy as np

config_path, input_dir = sys.argv[1:]
cfg = tomllib.loads(Path(config_path).read_text())
inputs = Path(input_dir)
cross = cfg["crosscheck"]
rate = cfg["scan"]["sampling_rate_hz"]
assert cfg["scan"]["preset"] == "LiteBIRD"
SPIN_SUN_DEG, SPIN_BORESIGHT_DEG, PREC_MIN, SPIN_MIN = 45.0, 50.0, 192.348, 20.0


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def rz(a):
    return np.array([0.0, 0.0, np.sin(a / 2), np.cos(a / 2)])


def ry(a):
    return np.array([0.0, np.sin(a / 2), 0.0, np.cos(a / 2)])


def detector_quat(det):
    """Falcons detector_quat(theta, phi; psi) = Rz(phi) Ry(theta) Rz(psi), (x, y, z, w)."""
    th, ph, ps = (np.deg2rad(det[k]) for k in ("focal_theta_deg", "focal_phi_deg", "orientation_deg"))
    return qmul(rz(ph), qmul(ry(th), rz(ps)))


def read(path):
    with h5py.File(path) as f:
        return np.column_stack([f[k][:] for k in ("theta", "phi", "psi")])


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def direction(p):
    th, ph = p[:, 0], p[:, 1]
    return np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def compare(a, b):
    va, vb = direction(a), direction(b)
    sep = np.arctan2(np.linalg.norm(np.cross(va, vb), axis=1), np.sum(va * vb, axis=1))
    return dict(
        samples=int(len(a)),
        max_direction_sep_rad=float(sep.max()),
        max_abs_dtheta_rad=float(np.abs(a[:, 0] - b[:, 0]).max()),
        max_abs_dpsi_rad=float(np.abs(wrap(a[:, 2] - b[:, 2])).max()),
    )


# The bundled IMO is only needed to construct the Simulation; no IMO entry is read.
sim = lbs.Simulation(base_path=str(inputs / "lbs_crosscheck_sim"),
                     imo=lbs.Imo(flatfile_location=lbs.PTEP_IMO_LOCATION), start_time=0.0,
                     duration_s=cross["duration_s"], random_seed=0)
sim.set_scanning_strategy(
    scanning_strategy=lbs.SpinningScanningStrategy(
        spin_sun_angle_rad=np.deg2rad(SPIN_SUN_DEG), precession_rate_hz=1 / (PREC_MIN * 60),
        spin_rate_hz=1 / (SPIN_MIN * 60), start_time=0.0,
    ),
    delta_time_s=cross["delta_time_s"], append_to_report=False,
)
sim.set_instrument(lbs.InstrumentInfo(name="multidet-small-case",
                                      spin_boresight_angle_rad=np.deg2rad(SPIN_BORESIGHT_DEG)))
detectors = [
    lbs.DetectorInfo(name=d["name"], sampling_rate_hz=rate, quat=detector_quat(d),
                     pol_angle_rad=d["pol_angle_rad"])
    for d in cfg["detector"]
]
sim.create_observations(detectors=detectors, num_of_obs_per_detector=1,
                        split_list_over_processes=False, tods=[])
sim.prepare_pointings(append_to_report=False)
(obs,) = sim.observations
lbs_pointings, hwp = obs.get_pointings("all")
assert hwp is None

result = dict(litebird_sim_version=lbs.__version__, delta_time_s=cross["delta_time_s"],
              duration_s=cross["duration_s"], detectors={})
for index, det in enumerate(cfg["detector"]):
    name = det["name"]
    interp = read(inputs / f"crosscheck_falcons_interp_{name}.h5")
    exact = read(inputs / f"crosscheck_falcons_exact_{name}.h5")
    ref = np.asarray(lbs_pointings[index], dtype=np.float64)
    assert ref.shape == interp.shape, (ref.shape, interp.shape)
    result["detectors"][name] = dict(
        falcons_interp_vs_lbs=compare(interp, ref),
        falcons_exact_vs_interp=compare(exact, interp),
    )

target = inputs / "crosscheck_pointings.json"
if target.exists():
    raise SystemExit(f"refusing to overwrite {target}")
target.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
