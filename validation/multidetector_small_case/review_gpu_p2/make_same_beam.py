"""Claude review of Codex P2 (a85e866): inputs and config where both detectors share beam A.

    python -I make_same_beam.py CONFIG INPUT_DIR OUT_INPUT_DIR OUT_CONFIG

OUT_INPUT_DIR links every input file except beam_alm.h5, which is copied with the
beam-B rows of blm_teb and blm_teb_mmax replaced by beam A. This is what the
independent references read (they take beams[d] for detector d).
OUT_CONFIG adds beam_index = 1 to detector B, so the pipeline reads beam A for both
from the ORIGINAL inputs (exercising beam_index and the same-beam grouping), and sets
t2b_reference_epsilon = 1e-12 for the HWP-free reference.
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

config, inputs, out_inputs, out_config = map(Path, sys.argv[1:])
out_inputs.mkdir(parents=True, exist_ok=False)
for entry in inputs.iterdir():
    if entry.name != "beam_alm.h5":
        (out_inputs / entry.name).symlink_to(entry)
shutil.copyfile(inputs / "beam_alm.h5", out_inputs / "beam_alm.h5")
with h5py.File(out_inputs / "beam_alm.h5", "r+") as f:
    for name in ("blm_teb", "blm_teb_mmax"):
        data = f[name][...]
        assert data.shape[0] == 2 and not np.array_equal(data[0], data[1])
        data[1] = data[0]
        f[name][...] = data
    f.attrs["review_note"] = "Claude review P2-2: beam B replaced by beam A (same-beam grouping check)"

text = config.read_text()
for old, new in (('name = "B"\n', 'name = "B"\nbeam_index = 1            # review P2-2: beam A for detector B\n'),
                 ("t2b_reference_epsilon = 1e-10", "t2b_reference_epsilon = 1e-12")):
    assert text.count(old) == 1, old
    text = text.replace(old, new)
out_config.write_text(text)
print("wrote", out_inputs, out_config)
