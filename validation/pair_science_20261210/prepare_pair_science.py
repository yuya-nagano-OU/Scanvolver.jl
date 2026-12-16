"""Prepare inputs/configs for the matched-pair full-sky BB campaign (R3/R4).

Physical copies only (no symlink/hardlink); every input SHA256 recorded.
"""
from pathlib import Path
import hashlib, json, shutil, subprocess, tomllib
import h5py, healpy as hp, litebird_sim as lbs
import numpy as np

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
REPO = Path('/home/penzias/scanvolver_pair_science_a215b37_20261210')
COMMIT = 'a215b3702b19b848674119ff5de1649341b4b51a'
MASTER = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/runs/foreground_precision_nside512_20261026/inputs/harmonics_nside128.h5')
MASTER_SHA = '2818fcc31fe21295ad2c95e67ceb34af81cfcfbcccd1f7877e814dce351ab7bc'
OLD = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/science_validation_20261206/inputs_nside128')
OLD_BEAM_SHA = '0169b03a0613bb2ebdbf6d45bff6e714031c73c7500fc457435a37b97c9d5df2'
LMAX = 256
TENSOR_SEED_ROOT = 20261210


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def copy(src, dst):
    assert not dst.exists(), dst
    shutil.copyfile(src, dst)
    assert dst.stat().st_nlink == 1 and not dst.is_symlink()
    assert sha(src) == sha(dst)


def text(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def main():
    inputs = ROOT / 'inputs'
    assert inputs.is_dir() and not any(inputs.iterdir()), 'inputs must be new and empty'
    head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    assert head == COMMIT
    assert subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip() == ''
    assert sha(MASTER) == MASTER_SHA
    master = inputs / 'source_harmonics_nside128.h5'
    copy(MASTER, master)
    copy(OLD / 'beam_alm.h5', inputs / 'beam_alm.h5')
    assert sha(inputs / 'beam_alm.h5') == OLD_BEAM_SHA

    with h5py.File(master) as f:
        assert int(f.attrs['lmax']) == LMAX and text(f.attrs['units']) == 'uK_CMB'
        assert text(f.attrs['coordinates']) == 'Ecliptic'
        ids = [text(s) for s in f['sky_ids'][()]]
        alm = f['alm_real'][()] + 1j * f['alm_imag'][()]
        beam = f['elliptical/blm_real'][0] + 1j * f['elliptical/blm_imag'][0]
    with h5py.File(inputs / 'beam_alm.h5') as f:
        stored_beam = f['blm_teb'][0]
    assert np.array_equal(stored_beam, beam), 'beam file differs from master elliptical index 0'
    row = dict((sid, i) for i, sid in enumerate(ids))
    fg = alm[row['foreground_only']]
    cmb = [alm[row[f'cmb_seed{s:02d}']] for s in range(10)]
    cmb_fg00 = alm[row['cmb_plus_fg_seed00']]

    def only_t(a):
        b = np.zeros_like(a); b[0] = a[0]; return b

    def only_p(a):
        b = a.copy(); b[0] = 0; return b

    # Tensor r=1 realizations from the bundled PTEP file (uK^2).
    tpath = Path(lbs.__file__).parent / 'datautils' / 'Cls_Planck2018_for_PTEP_2020_tensor_r1.fits'
    tcls = hp.read_cl(str(tpath))[:, :LMAX + 1].copy()
    assert 1e-5 < tcls[2, 80] < 1e-3, 'unexpected tensor BB scale (expect uK^2)'
    tcls[:, :2] = 0
    tensors, tseeds = [], []
    saved = np.random.get_state()
    try:
        for k in range(2):
            derived = int(np.random.SeedSequence([TENSOR_SEED_ROOT, k, LMAX]).generate_state(1)[0])
            np.random.seed(derived)
            tensors.append(hp.synalm(tcls[:4], lmax=LMAX, new=True))
            tseeds.append(derived)
    finally:
        np.random.set_state(saved)
    t0_b = np.zeros_like(tensors[0]); t0_b[2] = tensors[0][2]

    skies = cmb + [fg, only_t(fg), only_p(fg), cmb_fg00, only_t(cmb[0]), only_p(cmb[0]),
                   tensors[0], tensors[1], t0_b]
    sky_ids = [f'cmb_seed{s:02d}' for s in range(10)] + [
        'fg402_full', 'fg402_I_only', 'fg402_P_only', 'cmb00_plus_fg402', 'cmb00_I_only',
        'cmb00_P_only', 'tensor_r1_t0', 'tensor_r1_t1', 'tensor_r1_t0_B_only']
    data = np.stack(skies)
    assert data.shape == (19, 3, hp.Alm.getsize(LMAX)) and np.isfinite(data).all()
    # m=0 coefficients must be real for a real sky.
    m0 = hp.Alm.getidx(LMAX, np.arange(LMAX + 1), 0)
    assert np.max(np.abs(data[:, :, m0].imag)) < 1e-12 * max(1.0, np.max(np.abs(data)))
    assert np.max(np.abs(cmb_fg00 - (cmb[0] + fg))) <= 1e-12 * np.max(np.abs(cmb_fg00))
    with h5py.File(inputs / 'sky_alm.h5', 'x') as f:
        f.attrs['coordinates'] = 'Ecliptic'
        f.attrs['lmax'] = LMAX
        f.attrs['units'] = 'uK_CMB'
        f.attrs['source_path'] = str(MASTER)
        f['alm_teb'] = data
        f['sky_ids'] = np.asarray(sky_ids, dtype=h5py.string_dtype())

    base = (OLD / 'config_Float64.toml').read_text()
    assert 'precision = "Float64"' in base and 'hwp = "ideal"' in base and 'count = 10' in base
    second = '\n'.join(['', '[[detector]]', 'name = "B"', 'focal_theta_deg = 1.0',
                        'focal_phi_deg = 90.0', 'orientation_deg = 45.0', 'pol_angle_rad = 0.0',
                        'start_time_s = 0.0', 'duration_s = 31536000.0', 'weight = 1.0',
                        'beam_index = 1', ''])
    cases = dict(
        A_qpair_ideal=dict(pair='qpair', hwp='ideal', extra=''),
        B_qpair_none=dict(pair='qpair', hwp='none', extra=''),
        C_single_ideal=dict(pair='none', hwp='ideal', extra=''),
        D_qpair2_ideal=dict(pair='qpair', hwp='ideal', extra=second),
    )
    configs = (ROOT / 'configs'); configs.mkdir()
    written = dict()
    for case, spec in cases.items():
        for precision in ('Float64', 'Float32'):
            c = base.replace('case_id = "claude_f32_bb_nside128_Float64_hwp_ideal"',
                             f'case_id = "pair_science_{case}_{precision}"', 1)
            c = c.replace('count = 10', 'count = 19', 1)
            c = c.replace('hwp = "ideal"', f'hwp = "{spec["hwp"]}"', 1)
            c = c.replace('precision = "Float64"',
                          f'precision = "{precision}"\ndetector_pair = "{spec["pair"]}"', 1)
            c = c.rstrip('\n') + '\n' + spec['extra']
            parsed = tomllib.loads(c)
            assert parsed['convolution']['detector_pair'] == spec['pair']
            assert parsed['scan']['hwp'] == spec['hwp'] and parsed['sky']['count'] == 19
            assert parsed['convolution']['precision'] == precision
            path = configs / f'{case}_{precision}.toml'
            path.write_text(c)
            written[path.name] = sha(path)
    snapshot = dict((str(p.relative_to(REPO)), sha(p)) for folder in ('src', 'ext')
                    for p in sorted((REPO / folder).rglob('*')) if p.is_file())
    meta = dict(commit=COMMIT, repo=str(REPO), root=str(ROOT),
                manifest_sha256=sha(REPO / 'validation/gpu_pointing_geometry/Manifest.toml'),
                master_source=str(MASTER), master_sha256=MASTER_SHA,
                input_sha256=dict((n, sha(inputs / n)) for n in ('source_harmonics_nside128.h5', 'beam_alm.h5', 'sky_alm.h5')),
                sky_ids=sky_ids, tensor_cls_file=str(tpath), tensor_cls_sha256=sha(tpath),
                tensor_seeds=tseeds, tensor_seed_rule='SeedSequence([20261210,k,256]).generate_state(1)[0]',
                beam='elliptical index0: FWHM 50 arcmin, e=1.1, m<=30, synthetic (not an instrument beam)',
                config_sha256=written, source_sha256=snapshot,
                prepare_script_sha256=sha(Path(__file__)))
    (ROOT / 'setup.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(dict((k, v) for k, v in meta.items() if k != 'source_sha256'), indent=2))


if __name__ == '__main__':
    main()
