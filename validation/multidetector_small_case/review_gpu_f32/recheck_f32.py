"""Claude review of Codex's many-detector Float32 study (2ef4c5d): recompute it.

    python -I recheck_f32.py STUDY_DIR OUT_JSON [KIND:COUNT,...]

Independent of Codex's analysis code. For every HWP mode and detector count:
- run records: precision, group_beams, number of detector groups, operator builds,
  hits, completion, from each measurement.toml;
- configs: detector count, all beam_index 1, distinct start times / orientations /
  focal positions, weights, HWP offsets;
- maps: masks of the three variants; for every sky and Stokes the RMS ratio
  RMS(m - m64)/RMS(m64) and max|m - m64|/max|m64| of Float32 individual and grouped,
  and the grouped-minus-individual difference in units of RMS(m64);
- hits, weight sums and pixel statistics equal between variants.
Default cases: none and ideal at 32, 128 and 512 detectors (Codex's study).
Prints a table and writes OUT_JSON. Reports, does not judge.
"""
import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np

root, out = Path(sys.argv[1]), Path(sys.argv[2])
variants = ("f64_grouped", "f32_individual", "f32_grouped")
result = {}
cases = ([(c.split(":")[0], int(c.split(":")[1])) for c in sys.argv[3].split(",")] if len(sys.argv) > 3
         else [(k, n) for k in ("none", "ideal") for n in (32, 128, 512)])
for kind, count in cases:
    if True:
        case = {}
        maps, files = {}, {}
        for v in variants:
            d = root / kind / f"d{count}" / v
            m = tomllib.loads((d / "measurement.toml").read_text())
            s = m["summary"]
            cfg = tomllib.loads((d / "config.toml").read_text())
            dets = cfg["detector"]
            case[v] = dict(
                precision=s["precision"], group_beams=s["group_beams"], groups=len(s["detector_groups"]),
                group_sizes=sorted({len(g) for g in s["detector_groups"]}),
                operator_builds=s["counts"]["operator_builds"], selected_hits=s["counts"]["selected_hits"],
                complete=s["complete"], elapsed_s=round(m["elapsed_seconds"], 2), hwp=s["hwp_response"],
                n_det=len(dets), beam_indices=sorted({d["beam_index"] for d in dets}),
                distinct_start=len({d["start_time_s"] for d in dets}),
                distinct_orientation=len({d["orientation_deg"] for d in dets}),
                distinct_focal=len({(d["focal_theta_deg"], d["focal_phi_deg"]) for d in dets}),
                weights=sorted({d["weight"] for d in dets}),
                hwp_offsets=sorted({d.get("hwp_angle_offset_rad") for d in dets}, key=str),
                config_precision=cfg["convolution"]["precision"])
            f = h5py.File(d / "maps.h5", "r")
            files[v] = f
            maps[v] = f["map"][...]
        ref = maps["f64_grouped"]
        fin = {v: np.isfinite(maps[v]) for v in variants}
        case["masks_equal"] = all(np.array_equal(fin[v], fin["f64_grouped"]) for v in variants)
        comp = []
        for sky in range(ref.shape[0]):
            for k in range(ref.shape[1]):
                good = fin["f64_grouped"][sky, k]
                r = ref[sky, k, good]
                rms, mx = np.sqrt(np.mean(r ** 2)), np.max(np.abs(r))
                row = dict(sky=sky, stokes=k)
                for v in ("f32_individual", "f32_grouped"):
                    dlt = maps[v][sky, k, good] - r
                    row[v + "_rms"] = float(np.sqrt(np.mean(dlt ** 2)) / rms)
                    row[v + "_mom"] = float(np.max(np.abs(dlt)) / mx)
                gi = maps["f32_grouped"][sky, k, good] - maps["f32_individual"][sky, k, good]
                row["grouped_minus_individual_rms"] = float(np.sqrt(np.mean(gi ** 2)) / rms)
                row["grouped_minus_individual_mom"] = float(np.max(np.abs(gi)) / mx)
                comp.append(row)
        case["components"] = comp
        for key in ("f32_individual_rms", "f32_grouped_rms", "f32_individual_mom", "f32_grouped_mom",
                    "grouped_minus_individual_rms", "grouped_minus_individual_mom"):
            case["max_" + key] = max(c[key] for c in comp)
        case["max_grouped_over_individual_rms"] = max(c["f32_grouped_rms"] / c["f32_individual_rms"] for c in comp)
        stats = {}
        for name in ("hits", "weight_sum", "detector_psi2_sum", "detector_psi4_sum", "h2", "h4", "inverse_condition"):
            a = files["f64_grouped"][name][...]
            stats[name] = {v: (bool(np.array_equal(files[v][name][...], a)) if name in ("hits", "weight_sum")
                               else float(np.max(np.abs(files[v][name][...] - a)) / np.max(np.abs(a))))
                           for v in ("f32_individual", "f32_grouped")}
        case["statistics_vs_f64"] = stats
        case["valid_pixels"] = int(fin["f64_grouped"][0, 0].sum())
        for f in files.values():
            f.close()
        result[f"{kind}_{count}"] = case
        print(kind, count, "masks", case["masks_equal"], "valid", case["valid_pixels"],
              "rms ind/grp %.4e %.4e" % (case["max_f32_individual_rms"], case["max_f32_grouped_rms"]),
              "mom ind/grp %.4e %.4e" % (case["max_f32_individual_mom"], case["max_f32_grouped_mom"]),
              "g-i rms %.3e mom %.3e" % (case["max_grouped_minus_individual_rms"], case["max_grouped_minus_individual_mom"]),
              "ratio %.6f" % case["max_grouped_over_individual_rms"], flush=True)
        for v in variants:
            print("   ", v, {k: case[v][k] for k in ("precision", "config_precision", "group_beams", "groups", "group_sizes",
                                                  "operator_builds", "selected_hits", "elapsed_s", "hwp", "n_det",
                                                  "beam_indices", "distinct_start", "distinct_orientation",
                                                  "distinct_focal", "weights", "hwp_offsets")})
        print("    stats", stats)
out.write_text(json.dumps(result, indent=1))
