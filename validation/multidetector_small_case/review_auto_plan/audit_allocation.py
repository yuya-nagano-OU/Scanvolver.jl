"""Claude (2026-12-04): read-only audit of chunk allocation in checkpoint files written by the code.

    python -I audit_allocation.py OUT_JSON ROOT...

Every *.h5 under ROOT (inputs/ and coverage_*.h5 skipped) that has the checkpoint schema
attribute. Per file: the `checkpoint_chunk_allocation` attribute; for every chunked dataset,
the allocation time from its creation property list (h5py, independent of HDF5.jl), the number
of allocated chunks against the full count, and the largest chunk end against the file size
and against the end-of-file address recorded in the superblock (EOA, parsed here from the raw
superblock, versions 0-3). The corrupted legacy file of Codex's test has chunks beyond its EOA.
Files are opened read-only; nothing is written to ROOT.
"""
import json
import math
import os
import sys
from pathlib import Path

import h5py

out_json, *roots = sys.argv[1:]
def superblock_eoa(path):
    with open(path, "rb") as f:
        head = f.read(96)
    assert head[:8] == b"\x89HDF\r\n\x1a\n", "superblock not at offset 0"
    version = head[8]
    if version in (0, 1):
        size_o = head[13]
        start = 24 if version == 0 else 28
        base = int.from_bytes(head[start:start + size_o], "little")
        eoa = int.from_bytes(head[start + 2 * size_o:start + 3 * size_o], "little")
    else:
        size_o = head[9]
        base = int.from_bytes(head[12:12 + size_o], "little")
        eoa = int.from_bytes(head[12 + 2 * size_o:12 + 3 * size_o], "little")
    return version, base + eoa


names = {h5py.h5d.ALLOC_TIME_EARLY: "early", h5py.h5d.ALLOC_TIME_INCR: "incremental",
         h5py.h5d.ALLOC_TIME_LATE: "late", h5py.h5d.ALLOC_TIME_DEFAULT: "default"}
result = {}
for root in roots:
    for path in sorted(Path(root).rglob("*.h5")):
        if "inputs" in path.parts or path.name.startswith("coverage_"):
            continue
        try:
            f = h5py.File(path, "r")
        except OSError as err:
            result[str(path)] = {"open_error": str(err)}
            continue
        with f:
            schema = f.attrs.get("schema")
            if schema is None:
                continue
            size = os.path.getsize(path)
            version, eoa = superblock_eoa(path)
            entry = {"attribute": str(f.attrs.get("checkpoint_chunk_allocation", "absent")), "datasets": {},
                     "file_size": size, "superblock_version": version, "eoa": eoa}
            for name, ds in f.items():
                if not isinstance(ds, h5py.Dataset) or ds.chunks is None:
                    continue
                alloc = names.get(ds.id.get_create_plist().get_alloc_time(), "other")
                full = math.prod(math.ceil(s / c) for s, c in zip(ds.shape, ds.chunks))
                ends = []
                try:
                    ds.id.chunk_iter(lambda info: ends.append(info.byte_offset + info.size))
                except Exception as err:          # e.g. the preserved corrupted legacy file
                    entry["datasets"][name] = {"alloc": alloc, "chunks": -1, "full": full,
                                               "max_end_within_file": False, "max_end_within_eoa": False,
                                               "error": str(err)[:200]}
                    continue
                entry["datasets"][name] = {"alloc": alloc, "chunks": len(ends), "full": full,
                                           "max_end_within_file": (max(ends) <= size) if ends else True,
                                           "max_end_within_eoa": (max(ends) <= eoa) if ends else True}
            ds_list = entry["datasets"].values()
            entry["all_early"] = bool(ds_list) and all(d["alloc"] == "early" for d in ds_list)
            entry["all_chunks_allocated"] = all(d["chunks"] == d["full"] for d in ds_list)
            entry["all_ends_within_file"] = all(d["max_end_within_file"] for d in ds_list)
            entry["all_ends_within_eoa"] = all(d["max_end_within_eoa"] for d in ds_list)
            entry["chunked_datasets"] = len(entry["datasets"])
            result[str(path)] = entry

Path(out_json).write_text(json.dumps(result, indent=1))
summary = {}
for path, e in result.items():
    if "open_error" in e:
        key = "open_error"
    else:
        key = (e["attribute"], e["all_early"], e["all_chunks_allocated"], e["all_ends_within_file"],
               e["all_ends_within_eoa"], e["chunked_datasets"], e["superblock_version"])
    summary.setdefault(str(key), []).append(path)
for key, paths in summary.items():
    print(f"{len(paths):4d}  (attribute, all_early, all_chunks_allocated, ends_within_file, ends_within_eoa, "
          f"chunked datasets, superblock version) = {key}")
    for p in paths[:4]:
        print("        ", p)
