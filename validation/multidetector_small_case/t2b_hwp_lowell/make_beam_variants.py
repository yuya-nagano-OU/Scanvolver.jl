"""Claude T2b l<2 check: the monopole-only sky with simplified beams.

    python -I make_beam_variants.py MONOPOLE_INPUT_DIR OUT_ROOT

OUT_ROOT/monopole_beamT/: beam E = B = 0 (T beam kept).
OUT_ROOT/monopole_beam00/: beam with only T b_00 (everything else zero).
Every other input is linked.
"""
import shutil
import sys
from pathlib import Path

import h5py

src, root = Path(sys.argv[1]), Path(sys.argv[2])
for name in ("monopole_beamT", "monopole_beam00"):
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    for entry in src.iterdir():
        if entry.name != "beam_alm.h5":
            (out / entry.name).symlink_to(entry.resolve())
    shutil.copyfile(src / "beam_alm.h5", out / "beam_alm.h5")
    with h5py.File(out / "beam_alm.h5", "r+") as f:
        b = f["blm_teb_mmax"][...]
        b[:, 1:3] = 0
        if name == "monopole_beam00":
            b[:, 0, 1:] = 0
        f["blm_teb_mmax"][...] = b
        f.attrs["review_note"] = f"T2b l<2 check: {name} (make_beam_variants.py)"
