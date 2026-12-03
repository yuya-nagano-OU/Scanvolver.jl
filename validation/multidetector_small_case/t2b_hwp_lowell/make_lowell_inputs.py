"""T2b-HWP at l < 2: the T1 inputs with an intensity monopole and dipole added.

    python -I make_lowell_inputs.py CONFIG INPUT_DIR OUT_INPUT_DIR OUT_CONFIG

OUT_INPUT_DIR links every input except sky_alm.h5, which is copied with T a_00, a_10
and a_11 set for each sky: monopole T0 = 30 x the T map rms and a dipole of amplitude
10 x rms along a fixed direction per sky (the T1 skies have no power at l < 2). The
l < 2 part is checked against its definition, T0 + v . n, on the nside-32 pixel
centres. OUT_CONFIG is CONFIG with t2b_reference_epsilon = 1e-12 and [t2b_hwp] runs
"ideal" and "mueller" at kappa = beta_order = 16, plus "mueller_full_sum".
"""
import json
import shutil
import sys
from pathlib import Path

import h5py
import healpy as hp
import numpy as np

config, inputs, out_inputs, out_config = map(Path, sys.argv[1:])
out_inputs.mkdir(parents=True, exist_ok=False)
for entry in inputs.iterdir():
    if entry.name != "sky_alm.h5":
        (out_inputs / entry.name).symlink_to(entry)
shutil.copyfile(inputs / "sky_alm.h5", out_inputs / "sky_alm.h5")
directions = [(np.radians(60.0), np.radians(40.0)), (np.radians(120.0), np.radians(250.0))]
record = []
with h5py.File(out_inputs / "sky_alm.h5", "r+") as f:
    alm = f["alm_teb"][...]
    lmax = int(f.attrs["lmax"])
    nside = 32
    i00, i10, i11 = hp.Alm.getidx(lmax, 0, 0), hp.Alm.getidx(lmax, 1, 0), hp.Alm.getidx(lmax, 1, 1)
    for s in range(alm.shape[0]):
        assert abs(alm[s, 0, i00]) < 1e-6 and alm[s, 0, i10] == 0 and alm[s, 0, i11] == 0
        rms = float(np.std(hp.alm2map(alm[s, 0].copy(), nside, lmax=lmax)))
        t0, amp = 30 * rms, 10 * rms
        v = amp * hp.ang2vec(*directions[s])
        a00 = t0 * np.sqrt(4 * np.pi)
        a10 = v[2] / np.sqrt(3 / (4 * np.pi))
        a11 = complex(-v[0], v[1]) / np.sqrt(3 / (2 * np.pi))
        alm[s, 0, i00], alm[s, 0, i10], alm[s, 0, i11] = a00, a10, a11
        low = np.zeros(alm.shape[2], dtype=complex)
        low[[i00, i10, i11]] = a00, a10, a11
        n = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside))))
        check = float(np.max(np.abs(hp.alm2map(low, nside, lmax=lmax) - (t0 + v @ n))) / (t0 + amp))
        assert check < 1e-12, check
        record.append(dict(sky=s, t_rms=rms, monopole=t0, dipole_vector=v.tolist(), dipole_amplitude=amp,
                           definition_check_max_rel=check))
    f["alm_teb"][...] = alm
    f.attrs["review_note"] = "T2b-HWP l<2: T monopole 30 x rms and dipole 10 x rms added (make_lowell_inputs.py)"
(out_inputs / "lowell_added.json").write_text(json.dumps(record, indent=1))

text = config.read_text()
for old, new in (("t2b_reference_epsilon = 1e-10", "t2b_reference_epsilon = 1e-12"),
                 ('cases = ["ideal", "mueller", "fourier_ideal"]', 'cases = ["ideal", "mueller"]'),
                 ("settings = [[8, 8], [12, 12], [16, 16]]", "settings = [[16, 16]]")):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
out_config.write_text(text)
print(json.dumps(record, indent=1))
