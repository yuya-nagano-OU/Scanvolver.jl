"""Claude's reproduction of the monopole incident (2026-12-03).

    python -I make_injection_inputs.py MONOPOLE_INPUT_DIR BACKUP_BEAM OUT_ROOT

MONOPOLE_INPUT_DIR: the 2026-12-02 monopole-only folder (its own sky_alm.h5; beam_alm.h5
links to the shared beam, repaired since). Both files are read only.
BACKUP_BEAM: Codex's copy of beam_alm.h5 before the repair (read only, for comparison).
Writes two input folders holding independent copies of sky_alm.h5 and beam_alm.h5 only:
  OUT_ROOT/consistent/      the repaired beam (blm_teb equals blm_teb_mmax)
  OUT_ROOT/a_b00_plus_1e-9/ detector A's blm_teb T b_00 + 1e-9, nothing else changed
                            (what test_banks.jl did through the symlink)
and checks that the second beam equals the backup element by element.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

src, backup, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
record = {}
for name in ("consistent", "a_b00_plus_1e-9"):
    out = root / name
    out.mkdir(parents=True, exist_ok=False)
    for f in ("sky_alm.h5", "beam_alm.h5"):
        source = (src / f).resolve()
        shutil.copyfile(source, out / f)
        assert not (out / f).is_symlink() and not os.path.samefile(source, out / f)
    with h5py.File(out / "beam_alm.h5", "r+") as f:
        full, small = f["blm_teb"][...], f["blm_teb_mmax"][()]
        assert np.array_equal(full[:, :, :small.shape[2]], small), "source beam not consistent"
        if name != "consistent":
            full[0, 0, 0] += 1e-9
            f["blm_teb"][...] = full
            f.attrs["review_note"] = "monopole incident reproduction: A blm_teb T b00 + 1e-9 (make_injection_inputs.py)"
    with h5py.File(out / "beam_alm.h5") as f, h5py.File(backup) as g:
        record[name] = {ds: int(np.count_nonzero(f[ds][()] != g[ds][()])) for ds in ("blm_teb", "blm_teb_mmax")}
        record[name]["A_b00_blm_teb"] = repr(f["blm_teb"][0, 0, 0])
print(json.dumps(record, indent=1))
assert record["a_b00_plus_1e-9"]["blm_teb"] == 0 and record["a_b00_plus_1e-9"]["blm_teb_mmax"] == 0
assert record["consistent"]["blm_teb"] == 1 and record["consistent"]["blm_teb_mmax"] == 0
(root / "injection_inputs.json").write_text(json.dumps(record, indent=1))
