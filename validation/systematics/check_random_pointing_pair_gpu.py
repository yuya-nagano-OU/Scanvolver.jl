"""Verify generic on-the-fly GPU runs of two separately configured detectors with
independent per-detector jitter against the independent pair TOD (seed pair 0).

  gpu_b_*   detector B alone ("compare_B", orientation +90 deg, seed 142)
  gpu_ab_*  native two-detector config, A ("compare", seed 42) + B (seed 142),
            each with a detector-local pointing_error seed and its own Philox key
On the committed ring:
  * B's weighted RHS (jitter - nominal) equals the TOD RHS of B;
  * the two-detector RHS equals RHS_A + RHS_B, i.e. its spin-2 row is
    2 sum D exp(i chi_A) of the half difference;
  * the joint two-analyzer IQU solution's Q/U equals the 2x2 fit of D
    (I decouples exactly for a co-pointed matched orthogonal pair);
  * (AB - B) equals the earlier single-detector GPU run of A (seed 42).
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from i2p_estimators import condition_mask, solve


def committed(f, npix):
    mask = np.zeros(npix, bool)
    for row in f["pixel_blocks"][:].T[f["block_completed"][:] == 1]:
        mask[row[2] - 1:row[3]] = True
    return mask


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main(gpu, tod, prior):
    out = {}
    with h5py.File(tod / "pair_tod_rhs.h5") as t:
        hits = t["hits"][:]; npix = len(hits)
        RA, RB = t["A/actual"][0], t["B/actual"][0]
        mA = t["A/moments"][:] / hits
        assert t["A/seeds"][0] == 42 and t["B/seeds"][0] == 142
    h2 = mA[0] + 1j * mA[1]; h4 = mA[2] + 1j * mA[3]
    f = {k: h5py.File(gpu / f"gpu_{k}/maps.h5") for k in ("ab_nominal", "ab_jitter", "b_nominal", "b_jitter")}
    pa = {k: h5py.File(prior / f"gpu_{k}/maps.h5") for k in ("nominal", "jitter")}
    try:
        mask = np.ones(npix, bool)
        for x in list(f.values()) + list(pa.values()):
            mask &= committed(x, npix)
        mask &= condition_mask(h2, h4)
        out["ring_pixels"] = int(mask.sum())
        out["detectors_ab"] = f["ab_jitter"].attrs["detectors"].decode() if isinstance(f["ab_jitter"].attrs["detectors"], bytes) else str(f["ab_jitter"].attrs["detectors"])
        for k, x in f.items():
            h = x["hits"][:][:, mask]
            for row in h:
                np.testing.assert_array_equal(row, hits[mask])
        def delta(a, b):
            return a["weighted_rhs"][:][:, :, mask] - b["weighted_rhs"][:][:, :, mask]
        def as_rows(c):  # (sky, 2, pix) complex -> (sky, 3, pix) real (1, cos, sin)
            return np.stack((c[:, 0].real, c[:, 1].real, c[:, 1].imag), axis=1)
        dB = as_rows(delta(f["b_jitter"], f["b_nominal"]))
        dAB = as_rows(delta(f["ab_jitter"], f["ab_nominal"]))
        dA_prior = as_rows(delta(pa["jitter"], pa["nominal"]))
        out["B_only_vs_tod_B"] = {s: rel(dB[i], RB[i][:, mask]) for i, s in enumerate(("T_only", "P_only"))}
        out["AB_vs_tod_A_plus_B"] = {s: rel(dAB[i], (RA[i] + RB[i])[:, mask]) for i, s in enumerate(("T_only", "P_only"))}
        out["AB_minus_B_vs_prior_single_A_gpu"] = {s: rel(dAB[i] - dB[i], dA_prior[i]) for i, s in enumerate(("T_only", "P_only"))}
        out["prior_single_A_gpu_vs_tod_A"] = {s: rel(dA_prior[i], RA[i][:, mask]) for i, s in enumerate(("T_only", "P_only"))}
        # joint IQU solution vs 2x2 fit of the half difference
        w = f["ab_jitter"]["weight_sum"][:][mask]
        maps = f["ab_jitter"]["map"][:][:, :, mask] - f["ab_nominal"]["map"][:][:, :, mask]
        ROW = np.array([1., -1., -1.])[:, None]
        sub = lambda x: x[..., mask] if x.ndim > 1 else x[mask]
        hm = hits[mask]
        joint = {}
        for i, s in enumerate(("T_only", "P_only")):
            D = .5 * (RA[i] - RB[i] * ROW)[:, mask] / hm
            ref2 = solve(D, h2[mask], h4[mask], 2)
            ref3 = solve(D, h2[mask], h4[mask], 3)
            gq = maps[i, 1:]
            joint[s] = dict(joint_QU_vs_D_2x2=rel(gq, ref2), joint_QU_vs_D_3x3=rel(gq, ref3),
                            joint_I_vs_sum_stream_mean=rel(maps[i, 0], .5 * (RA[i][0] + RB[i][0])[mask] / hm),
                            rms_D_2x2=float(np.sqrt(np.mean(ref2 ** 2))))
        out["joint_two_detector_iqu"] = joint
        out["joint_h2_abs_max"] = float(np.max(np.abs(f["ab_jitter"]["h2"][:][mask])))
        out["weight_sum_over_hits"] = float(np.max(np.abs(w / (2 * hm) - 1)))
        for k in ("pointing_error_key_scheme", "pointing_error_rng", "detectors", "detector_weights"):
            v = f["ab_jitter"].attrs[k]
            out[f"ab_attr_{k}"] = v.decode() if isinstance(v, bytes) else (v.tolist() if hasattr(v, "tolist") else v)
    finally:
        for x in list(f.values()) + list(pa.values()):
            x.close()
    tol = 2e-6
    checks = [*out["B_only_vs_tod_B"].values(), *out["AB_vs_tod_A_plus_B"].values(),
              *out["AB_minus_B_vs_prior_single_A_gpu"].values(),
              *[v["joint_QU_vs_D_2x2"] for v in out["joint_two_detector_iqu"].values()]]
    out["max_relative_discrepancy"] = max(checks)
    out["passed"] = bool(max(checks) < tol)
    (gpu / "gpu_pair_comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    assert out["passed"], out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gpu", type=Path); p.add_argument("tod", type=Path); p.add_argument("prior", type=Path)
    a = p.parse_args(); main(a.gpu, a.tod, a.prior)
