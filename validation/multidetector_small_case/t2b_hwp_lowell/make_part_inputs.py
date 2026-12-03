"""Claude T2b l<2 check: single-part skies from the l<2 inputs.

    python -I make_part_inputs.py LOWELL_INPUT_DIR OUT_ROOT

Writes OUT_ROOT/{monopole,dipole}/ linking every input except sky_alm.h5, whose
alm_teb keeps only T a_00 (monopole) or only T a_1m (dipole) of each sky; everything
else, E and B included, is zero.
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

src, root = Path(sys.argv[1]), Path(sys.argv[2])
for name, keep in (("monopole", [0]), ("dipole", None)):
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    for entry in src.iterdir():
        if entry.name not in ("sky_alm.h5", "lowell_added.json"):
            (out / entry.name).symlink_to(entry.resolve())
    shutil.copyfile(src / "sky_alm.h5", out / "sky_alm.h5")
    with h5py.File(out / "sky_alm.h5", "r+") as f:
        alm = f["alm_teb"][...]
        lmax = int(f.attrs["lmax"])
        idx = [0] if keep else [1, lmax + 1]          # (0,0) or (1,0), (1,1) in healpy packing
        part = np.zeros_like(alm)
        part[:, 0, idx] = alm[:, 0, idx]
        f["alm_teb"][...] = part
        f.attrs["review_note"] = f"T2b l<2 check: {name} only (make_part_inputs.py)"
    print(name, "kept indices", idx)
