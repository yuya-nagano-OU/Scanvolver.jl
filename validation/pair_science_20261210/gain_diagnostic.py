"""Gain-like component of the Float32 map error (R4 diagnostic, finished runs only).

For each sky: map-space projection g_map = <M64 dM>/<M64^2> per Stokes over the
full sky, and harmonic g_X(band) = sum (2l+1) C_l(X64, dX) / sum (2l+1) C_l(X64)
with the correlation coefficient rho for X = T, E, B. A pure calibration error
M32 = (1+g) M64 gives g_map = g_X = g and rho = 1; uncorrelated rounding gives
g ~ 0. The residual after removing the best-fit common gain is also reported.
usage: gain_diagnostic.py CASE (reads runs/CASE_Float{64,32}/maps.h5)
"""
from pathlib import Path
import hashlib, json, sys
import h5py, healpy as hp
import numpy as np

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
BANDS = ((2, 10), (11, 30), (31, 100), (101, 200), (201, 256))


def text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def main():
    case = sys.argv[1]
    out = ROOT / 'analysis' / case / 'gain_diagnostic.json'
    assert not out.exists(), out
    with h5py.File(ROOT / 'runs' / (case + '_Float64') / 'maps.h5', 'r') as f64, \
         h5py.File(ROOT / 'runs' / (case + '_Float32') / 'maps.h5', 'r') as f32:
        for f in (f64, f32):
            assert int(f['run_state'][()].ravel()[0]) == 1
        M64, M32 = f64['map'][()], f32['map'][()]
    with h5py.File(ROOT / 'inputs' / 'sky_alm.h5', 'r') as f:
        ids = [text(s) for s in f['sky_ids'][()]]
        lmax = int(f.attrs['lmax'])
    ell = np.arange(lmax + 1)
    res = dict(case=case, definition=__doc__.strip().splitlines()[0],
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), skies={})
    for i, s in enumerate(ids):
        m64, d = M64[i], M32[i] - M64[i]
        entry = dict(g_map={}, harmonic={})
        for k, st in enumerate('IQU'):
            den = float(np.dot(m64[k], m64[k]))
            entry['g_map'][st] = float(np.dot(m64[k], d[k]) / den) if den > 0 else None
        p = m64[1:3].ravel()
        if np.dot(p, p) > 0:
            gp = float(np.dot(p, d[1:3].ravel()) / np.dot(p, p))
            resid = d[1:3].ravel() - gp * p
            entry['g_map_QU'] = gp
            entry['QU_error_rms_fraction_removed_by_gain'] = float(1 - np.dot(resid, resid) / np.dot(d[1:3].ravel(), d[1:3].ravel()))
        a64 = hp.map2alm(np.ascontiguousarray(m64), lmax=lmax, pol=True, iter=3)
        ad = hp.map2alm(np.ascontiguousarray(d), lmax=lmax, pol=True, iter=3)
        for j, X in enumerate('TEB'):
            c64 = hp.alm2cl(a64[j])
            cx = hp.alm2cl(a64[j], ad[j])
            cd = hp.alm2cl(ad[j])
            band = {}
            for lo, hi in BANDS:
                sl = slice(lo, hi + 1)
                w = 2 * ell[sl] + 1
                s64, sx, sd = np.sum(w * c64[sl]), np.sum(w * cx[sl]), np.sum(w * cd[sl])
                if s64 > 0 and sd > 0:
                    band['%d-%d' % (lo, hi)] = dict(g=float(sx / s64), rho=float(sx / np.sqrt(s64 * sd)))
            entry['harmonic'][X] = band
        res['skies'][s] = entry
    # Diagnostic only (raw results in analysis.json stay primary): delta r after removing
    # the best-fit common Q/U gain of each map, i.e. what remains if a per-map calibration
    # absorbed the coherent part. Same pipeline_l2_200 projector as analyze_pair_bb.py.
    cv = np.load(ROOT / 'analysis' / case / 'curves.npz')
    L, S = cv['lens_obs_pipeline'], cv['tensor_obs_pipeline']
    w = np.zeros(lmax + 1)
    sel = (ell >= 2) & (ell <= 200)
    w[sel] = (2 * ell[sel] + 1) / 2 * S[sel] / L[sel] ** 2
    w /= np.dot(w, S)
    idx = {s: i for i, s in enumerate(ids)}

    def corrected(m64, d, g):
        dd = d.copy()
        dd[1:3] -= g * m64[1:3]
        dd[0] = 0
        a = hp.map2alm(np.ascontiguousarray(m64), lmax=lmax, pol=True, iter=3)[2]
        b = hp.map2alm(np.ascontiguousarray(dd), lmax=lmax, pol=True, iter=3)[2]
        auto, cross = hp.alm2cl(b), 2 * hp.alm2cl(a, b)
        return dict(gain_removed=g, error_auto=float(w @ auto), twice_cross=float(w @ cross),
                    total_shift=float(w @ (auto + cross)))
    gc = {}
    for s in ids:
        g = res['skies'][s].get('g_map_QU')
        if g is not None:
            gc[s] = corrected(M64[idx[s]], M32[idx[s]] - M64[idx[s]], g)
    sub64 = M64[idx['cmb00_plus_fg402']] - M64[idx['fg402_full']]
    dsub = (M32[idx['cmb00_plus_fg402']] - M32[idx['fg402_full']]) - sub64
    g_cf = res['skies']['cmb00_plus_fg402']['g_map_QU']
    g_f = res['skies']['fg402_full']['g_map_QU']
    # each map corrected by its own fitted gain before the subtraction
    dsub_c = dsub - g_cf * M64[idx['cmb00_plus_fg402']] + g_f * M64[idx['fg402_full']]
    gc['fg_subtraction_toy'] = corrected(sub64, dsub_c, 0.0)
    gc['fg_subtraction_toy']['gain_removed'] = dict(cmb00_plus_fg402=g_cf, fg402_full=g_f)
    res['gain_removed_delta_r_pipeline_l2_200'] = gc
    out.write_text(json.dumps(res, indent=1) + '\n')
    for s in ('cmb_seed00', 'fg402_full', 'cmb00_plus_fg402', 'fg_subtraction_toy'):
        print('gain-removed', s, gc[s])
    for s in ('cmb_seed00', 'fg402_full', 'fg402_I_only', 'tensor_r1_t1'):
        e = res['skies'][s]
        print(s, 'g_map', e['g_map'], 'gQU', e.get('g_map_QU'), 'removed', e.get('QU_error_rms_fraction_removed_by_gain'))
        for X in 'TEB':
            print('   ', X, ' '.join('%s:g=%.2e,rho=%.3f' % (b, v['g'], v['rho']) for b, v in e['harmonic'][X].items()))


if __name__ == '__main__':
    main()
