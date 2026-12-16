"""Matched-pair full-sky BB / delta-r analysis of Float32 versus Float64 (R4).

Numerical (rounding) diagnostic only. Not a component-separation likelihood,
not an absolute Float64 accuracy statement and not a cosmological r bias for
foreground-containing maps. All spectra are C_ell in uK^2 (not D_ell), full
sky, no mask, no pixel window. Never divide by fsky: complete maps required.
"""
from pathlib import Path
import argparse, csv, hashlib, json, tomllib
import h5py, healpy as hp, litebird_sim as lbs
import numpy as np
from scipy.stats import t as student_t

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
RANGES = ((2, 200), (2, 30), (30, 200), (2, 256))
REFERENCES = dict(desired_precision_goal=1e-8, per_effect_reference=6.5e-6,
                  gain_paper_per_channel_reference=6.5e-6 / 22)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def theory(lmax):
    root = Path(lbs.__file__).parent / 'datautils'
    names = ['Cls_Planck2018_for_PTEP_2020_r0.fits', 'Cls_Planck2018_for_PTEP_2020_tensor_r1.fits']
    arrays = [hp.read_cl(str(root / n)) for n in names]
    # Bundled PTEP files are C_ell in uK^2 (no TUNIT). Pin with a physical scale check.
    assert 1e-7 < arrays[0][2, 80] < 1e-4 and 1e-5 < arrays[1][2, 80] < 1e-3
    lens = arrays[0][2, :lmax + 1].copy()
    tens = arrays[1][2, :lmax + 1].copy()
    lens[:2] = 0
    tens[:2] = 0
    meta = dict(units='uK^2', files={str(root / n): sha(root / n) for n in names})
    return lens, tens, meta


def projector(lens_obs, tensor_obs, lmin, lmax):
    """Noise-free inverse-variance tensor projector normalised so sum_l w_l S_l = 1."""
    ell = np.arange(len(lens_obs))
    sel = (ell >= lmin) & (ell <= lmax)
    w = np.zeros_like(lens_obs)
    w[sel] = (2 * ell[sel] + 1) / 2 * tensor_obs[sel] / lens_obs[sel] ** 2
    w /= np.dot(w, tensor_obs)
    assert np.isfinite(w).all()
    return w


def validate(f, analyzers):
    assert text(f.attrs['schema']) == 'Scanvolver.pointing_combined_hdf5.v1'
    assert int(f['run_state'][()].ravel()[0]) == 1, 'run incomplete'
    for key in ('block_completed', 'block_hits_verified', 'prepass_completed'):
        assert np.all(f[key][()] == 1), key
    assert np.isfinite(f['inverse_condition'][()]).all()
    npix = f['map'].shape[-1]
    assert int(f['block_valid_pixels'][()].sum()) == npix
    assert np.array_equal(f['block_selected_hits'][()], f['prepass_expected_hits'][()].sum(axis=0))
    prov = tomllib.loads(text(f.attrs['provenance_toml']))
    cfg = prov['config']
    expected = sum(int(round(d['duration_s'] * cfg['scan']['sampling_rate_hz'])) for d in cfg['detector'])
    hits = int(f['hits'][()].sum())
    assert hits == expected and int(f['block_selected_hits'][()].sum()) == expected
    wsum = float(np.sum(f['weight_sum'][()]))
    assert abs(wsum - analyzers * expected) <= 1e-9 * analyzers * expected, (wsum, analyzers, expected)
    pair = text(f.attrs['detector_pair']) if 'detector_pair' in f.attrs else 'none'
    return prov, dict(hits=hits, weight_sum=wsum, detector_pair=pair, npix=npix,
                      expected_base_samples=expected)


def stats(values):
    a = np.asarray(values, dtype=float)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else None
    se = sd / np.sqrt(n) if n > 1 else None
    half = float(student_t.ppf(.975, n - 1) * se) if n > 1 else None
    return dict(n=n, mean=mean, std_ddof1=sd, standard_error=se,
                mean_95pct_t_interval=None if half is None else [mean - half, mean + half],
                rms=float(np.sqrt(np.mean(a * a))), max_abs=float(np.max(np.abs(a))),
                min=float(a.min()), max=float(a.max()))


def alm_of(m, lmax):
    return hp.map2alm(np.ascontiguousarray(m), lmax=lmax, pol=True, iter=3)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', required=True)
    p.add_argument('--analyzers', type=int, required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((ROOT / 'setup.json').read_text())
    inputs = ROOT / 'inputs'
    assert sha(inputs / 'sky_alm.h5') == meta['input_sha256']['sky_alm.h5']
    with h5py.File(inputs / 'sky_alm.h5') as f:
        ids = [text(s) for s in f['sky_ids'][()]]
        lmax = int(f.attrs['lmax'])
        sky_in = f['alm_teb'][()]
        assert text(f.attrs['units']) == 'uK_CMB'
    idx = {s: i for i, s in enumerate(ids)}
    lens, tens, tmeta = theory(lmax)
    ell = np.arange(lmax + 1)
    gauss2 = hp.gauss_beam(np.radians(50 / 60), lmax=lmax) ** 2

    d64 = ROOT / 'runs' / (args.case + '_Float64')
    d32 = ROOT / 'runs' / (args.case + '_Float32')
    res = dict(case=args.case, analyzers_per_base_sample=args.analyzers,
               scope='Float32 minus Float64 numerical error, full sky, noiseless, matched campaign',
               analysis_script_sha256=sha(Path(__file__)), commit=meta['commit'],
               sky_ids=ids, lmax=lmax, templates=tmeta, references=REFERENCES,
               spectral=dict(package='healpy', version=hp.__version__, iter=3, pol=True,
                             fsky=1.0, mask='none', pixel_window=False, units='C_ell uK^2'),
               limitations=[
                   'Synthetic elliptical Gaussian beam (FWHM 50 arcmin, e=1.1, m<=30); not an instrument beam.',
                   'nside128/lmax256, one year at 5 Hz, noiseless; no component separation.',
                   'Raw foreground delta-r is the numerical error size of that channel, not an r bias.',
                   'Float64 absolute accuracy is outside this Float32-versus-Float64 comparison.'],
               skies={}, checks={})
    curves = dict(ell=ell, lens_bb=lens, tensor_bb_r1=tens, gauss_beam2=gauss2)
    with h5py.File(d64 / 'maps.h5') as f64, h5py.File(d32 / 'maps.h5') as f32:
        prov64, audit64 = validate(f64, args.analyzers)
        prov32, audit32 = validate(f32, args.analyzers)
        c64 = prov64['config']
        c32 = prov32['config']
        assert c64['convolution'].pop('precision') == 'Float64'
        assert c32['convolution'].pop('precision') == 'Float32'
        c64.pop('case_id', None)
        c32.pop('case_id', None)
        assert c64 == c32, 'physical configurations differ'
        for key in ('hits', 'pixel_blocks', 'weight_sum'):
            assert np.array_equal(f64[key][()], f32[key][()]), key
        M64 = f64['map'][()]
        M32 = f32['map'][()]
        res['physical_config'] = c64
        res['audit'] = dict(Float64=audit64, Float32=audit32,
                            sky_batch_size=int(f64.attrs['sky_batch_size']))
    assert M64.shape == M32.shape == (len(ids), 3, hp.nside2npix(128))
    assert np.isfinite(M64).all() and np.isfinite(M32).all()

    A64, A32, AD = {}, {}, {}
    for s, i in idx.items():
        A64[s] = alm_of(M64[i], lmax)
        A32[s] = alm_of(M32[i], lmax)
        AD[s] = alm_of(M32[i] - M64[i], lmax)

    # Pipeline B->B transfer from the B-only tensor sky (input alm carries no beam).
    bin_ = sky_in[idx['tensor_r1_t0_B_only'], 2]
    bout = A64['tensor_r1_t0_B_only'][2]
    T = np.zeros(lmax + 1)
    T[2:] = hp.alm2cl(bout, bin_)[2:] / hp.alm2cl(bin_)[2:]
    S_pipe = tens * T ** 2
    L_pipe = lens * T ** 2
    S_gauss = tens * gauss2
    L_gauss = lens * gauss2
    curves.update(transfer_BB=T, tensor_obs_pipeline=S_pipe, tensor_obs_gauss=S_gauss,
                  lens_obs_pipeline=L_pipe, lens_obs_gauss=L_gauss)
    # E->B leakage for tensor input: TEB output BB minus B-only output BB (same realization).
    leak = hp.alm2cl(A64['tensor_r1_t0'][2]) - hp.alm2cl(bout)
    curves['tensor_EB_leak'] = leak
    res['transfer'] = dict(
        definition='T_l = Re C_l(B_out,B_in)/C_l(B_in,B_in) from Float64 output of tensor_r1_t0_B_only',
        ratio_T2_over_gauss_beam2={str(l): float(T[l] ** 2 / gauss2[l]) for l in (2, 10, 30, 80, 150, 200, 256)},
        tensor_E_to_B_leak_over_S_pipe_max_l2_200=float(np.max(np.abs(leak[2:201]) / S_pipe[2:201])))
    W = {}
    for lo, hi in RANGES:
        W['pipeline_l%d_%d' % (lo, hi)] = projector(L_pipe, S_pipe, lo, hi)
        W['gauss_l%d_%d' % (lo, hi)] = projector(L_gauss, S_gauss, lo, hi)

    rows = []
    sel = (ell >= 2) & (ell <= 200)
    for s, i in idx.items():
        b64 = hp.alm2cl(A64[s][2])
        b32 = hp.alm2cl(A32[s][2])
        auto = hp.alm2cl(AD[s][2])
        twice = 2 * hp.alm2cl(A64[s][2], AD[s][2])
        shift = twice + auto
        direct = b32 - b64
        closure = float(np.max(np.abs(direct - shift)))
        assert closure <= 2e-11 * max(np.max(b64), 1e-300), ('closure', s, closure)
        proj = {k: dict(error_auto=float(w @ auto), twice_cross=float(w @ twice),
                        total_shift=float(w @ shift), direct_shift=float(w @ direct))
                for k, w in W.items()}
        num = np.mean((M32[i] - M64[i]) ** 2, axis=1)
        den = np.maximum(np.mean(M64[i] ** 2, axis=1), 1e-300)
        rms = np.sqrt(num / den)
        ra = auto[sel] / S_pipe[sel]
        rs = np.abs(shift[sel]) / S_pipe[sel]
        res['skies'][s] = dict(
            stokes_relative_rms=dict(zip('IQU', map(float, rms))),
            bb_identity_max_abs=closure, projections=proj,
            per_ell_l2_200=dict(
                error_auto_over_S_pipe_max=float(np.max(ra)),
                error_auto_over_S_pipe_argmax=int(ell[sel][np.argmax(ra)]),
                abs_shift_over_S_pipe_max=float(np.max(rs)),
                abs_shift_over_S_pipe_argmax=int(ell[sel][np.argmax(rs)])))
        for lab, arr in (('bb_f64', b64), ('bb_f32', b32), ('error_auto', auto), ('twice_cross', twice),
                         ('shift', shift), ('direct', direct)):
            curves[s + '__' + lab] = arr
        for l in range(lmax + 1):
            rows.append([s, l, b64[l], b32[l], auto[l], twice[l], shift[l], direct[l],
                         S_pipe[l], S_gauss[l], 1e-8 * S_pipe[l], L_pipe[l]])

    cmbs = ['cmb_seed%02d' % k for k in range(10)]
    res['cmb_seed_statistics'] = {
        k: dict(total_shift=stats([res['skies'][s]['projections'][k]['total_shift'] for s in cmbs]),
                error_auto=stats([res['skies'][s]['projections'][k]['error_auto'] for s in cmbs]),
                twice_cross=stats([res['skies'][s]['projections'][k]['twice_cross'] for s in cmbs]))
        for k in W}

    # Toy known-foreground subtraction: (CMB+FG) - FG within each precision.
    sub64 = M64[idx['cmb00_plus_fg402']] - M64[idx['fg402_full']]
    sub32 = M32[idx['cmb00_plus_fg402']] - M32[idx['fg402_full']]
    a64 = alm_of(sub64, lmax)
    ad = alm_of(sub32 - sub64, lmax)
    auto = hp.alm2cl(ad[2])
    shift = 2 * hp.alm2cl(a64[2], ad[2]) + auto
    res['fg_subtraction_toy'] = dict(
        note='known-foreground subtraction in map space; not multi-frequency component separation',
        projections={k: dict(error_auto=float(w @ auto), total_shift=float(w @ shift)) for k, w in W.items()},
        per_ell_error_auto_over_S_pipe_max_l2_200=float(np.max(auto[sel] / S_pipe[sel])),
        f64_residual_vs_cmb00_relative_l2=rel(sub64, M64[idx['cmb_seed00']]))
    curves['fg_subtraction__error_auto'] = auto
    curves['fg_subtraction__shift'] = shift

    lin = {}
    for M, tag in ((M64, 'Float64'), (M32, 'Float32')):
        lin[tag] = dict(
            fg_full_vs_I_plus_P=rel(M[idx['fg402_I_only']] + M[idx['fg402_P_only']], M[idx['fg402_full']]),
            cmb00_vs_I_plus_P=rel(M[idx['cmb00_I_only']] + M[idx['cmb00_P_only']], M[idx['cmb_seed00']]),
            cmbfg_vs_cmb_plus_fg=rel(M[idx['cmb_seed00']] + M[idx['fg402_full']], M[idx['cmb00_plus_fg402']]))
    res['checks']['linearity_relative_l2'] = lin
    split = {}
    for base in ('fg402', 'cmb00'):
        full = 'fg402_full' if base == 'fg402' else 'cmb_seed00'
        dfull = M32[idx[full]] - M64[idx[full]]
        dI = M32[idx[base + '_I_only']] - M64[idx[base + '_I_only']]
        dP = M32[idx[base + '_P_only']] - M64[idx[base + '_P_only']]
        entry = dict(
            QU_error_rms_full=float(np.sqrt(np.mean(dfull[1:3] ** 2))),
            QU_error_rms_I_only=float(np.sqrt(np.mean(dI[1:3] ** 2))),
            QU_error_rms_P_only=float(np.sqrt(np.mean(dP[1:3] ** 2))),
            delta_r_pipeline_l2_200={
                lab: res['skies'][nm]['projections']['pipeline_l2_200']['total_shift']
                for lab, nm in (('full', full), ('I_only', base + '_I_only'), ('P_only', base + '_P_only'))})
        for M, tag in ((M64, 'Float64'), (M32, 'Float32')):
            m = M[idx[base + '_I_only']]
            entry['I_only_QU_over_I_norm_' + tag] = float(np.linalg.norm(m[1:3]) / np.linalg.norm(m[0]))
        split[base] = entry
    res['checks']['component_split'] = split

    cal = {}
    for s in ('tensor_r1_t0', 'tensor_r1_t1', 'tensor_r1_t0_B_only'):
        bb = hp.alm2cl(A64[s][2])
        cal[s] = {k: float(w @ bb) for k, w in W.items()}
    cal['note'] = ('r_hat for an r=1 tensor sky processed by the same pipeline in Float64; the pipeline '
                   'template should give about 1 within realization scatter; the gauss template shows the '
                   'bias of the circular B_l^2 approximation. An injected r scales linearly.')
    g = 3e-5
    a = A64['cmb_seed00']
    bref = hp.alm2cl(a[2])
    da = alm_of(g * M64[idx['cmb_seed00']], lmax)
    anew = alm_of((1 + g) * M64[idx['cmb_seed00']], lmax)
    auto = hp.alm2cl(da[2])
    twice = 2 * hp.alm2cl(a[2], da[2])
    direct = hp.alm2cl(anew[2]) - bref
    w = W['pipeline_l2_200']
    expect = (2 * g + g * g) * bref
    kg = dict(g=g, expected=float(w @ expect), composed=float(w @ (auto + twice)),
              direct=float(w @ direct), auto_only=float(w @ auto))
    kg['closure_ok'] = bool(np.max(np.abs(auto + twice - expect)) < 1e-10 * np.max(expect))
    kg['negative_control_auto_only_rejected'] = bool(not np.isclose(w @ auto, w @ expect, rtol=1e-3))
    assert kg['closure_ok'] and kg['negative_control_auto_only_rejected']
    cal['known_gain'] = kg
    res['checks']['calibration'] = cal

    np.savez_compressed(out / 'curves.npz', **curves)
    with open(out / 'bb_per_ell.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['sky', 'ell', 'Cl_BB_F64_uK2', 'Cl_BB_F32_uK2', 'Cl_error_auto_uK2',
                     'twice_cross_uK2', 'signed_shift_uK2', 'direct_difference_uK2',
                     'S_tensor_r1_pipeline_uK2', 'S_tensor_r1_gauss_uK2', 'r1e-8_template_uK2',
                     'lens_obs_pipeline_uK2'])
        wr.writerows(rows)
    (out / 'analysis.json').write_text(json.dumps(res, indent=2) + '\n')
    print('ANALYSIS_DONE', args.case, out)


if __name__ == '__main__':
    main()
