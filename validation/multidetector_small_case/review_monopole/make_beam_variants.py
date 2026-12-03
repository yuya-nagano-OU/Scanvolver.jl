"""Claude T2b l<2 check: the monopole-only sky with simplified beams.

    python -I make_beam_variants.py MONOPOLE_INPUT_DIR OUT_ROOT

OUT_ROOT/monopole_beamT/: beam E = B = 0 (T beam kept).
OUT_ROOT/monopole_beam00/: beam with only T b_00 (everything else zero).
Every other input is linked (read only). beam_alm.h5 is an independent copy (checked).

2026-12-03 fix: the first version changed only blm_teb_mmax, which the references read.
Scanvolver reads blm_teb, so its runs kept the original beam. Both datasets are now
changed the same way, and blm_teb (m <= 4 block) must equal blm_teb_mmax before and after.
"""
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

src, root = Path(sys.argv[1]), Path(sys.argv[2])


def consistent(f):
    full, small = f["blm_teb"][()], f["blm_teb_mmax"][()]
    return np.array_equal(full[:, :, :small.shape[2]], small) and not np.any(full[:, :, small.shape[2]:])


for name in ("monopole_beamT", "monopole_beam00"):
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    for entry in src.iterdir():
        if entry.name != "beam_alm.h5":
            (out / entry.name).symlink_to(entry.resolve())
    source = (src / "beam_alm.h5").resolve()
    shutil.copyfile(source, out / "beam_alm.h5")
    dest = out / "beam_alm.h5"
    assert not dest.is_symlink() and not os.path.samefile(source, dest)
    with h5py.File(dest, "r+") as f:
        assert consistent(f), "blm_teb and blm_teb_mmax differ in the source"
        for ds in ("blm_teb", "blm_teb_mmax"):
            b = f[ds][...]
            b[:, 1:3] = 0
            if name == "monopole_beam00":
                b[:, 0, 1:] = 0          # index 0 is (l, m) = (0, 0) in both packings
            f[ds][...] = b
        assert consistent(f)
        f.attrs["review_note"] = f"T2b l<2 check: {name} (make_beam_variants.py, both datasets, 2026-12-03)"
    print(name, "ok")
