"""Claude review of Codex P3 (eca264a): kill the real pipeline mid-block and resume.

    python -I kill_driver.py JULIA PROJECT CONFIG INPUT_DIR OUTPUT_DIR DEVICE DELAY...

For the code in PROJECT: one uninterrupted reference run, then for every DELAY (s) a
fresh run that receives SIGKILL DELAY seconds after its second committed block,
followed by a resume process (public reader first, then resume=true). Each resumed
map is compared with the reference: masks, hits, weight sum and max over sky/Stokes
of max|dm|/max|m_ref|. Writes OUTPUT_DIR/kill_results.json. Reports, never judges:
the old code is expected to fail, the new one to recover.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

julia, project, config, inputs, out, device = sys.argv[1:7]
delays = [float(x) for x in sys.argv[7:]]
script = str(Path(__file__).with_name("kill_run.jl"))
out = Path(out)
out.mkdir(parents=True, exist_ok=False)


def run(dir, mode, delay=None):
    cmd = [julia, "--startup-file=no", f"--project={project}", script, config, inputs, str(dir), device, mode]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines, killed, commits = [], None, 0
    for line in p.stdout:
        lines.append(line.rstrip())
        if line.startswith("COMMIT "):
            commits += 1
            if delay is not None and commits == 2 and killed is None:
                time.sleep(delay)
                alive = p.poll() is None
                os.kill(p.pid, signal.SIGKILL)
                killed = dict(after_commits=2, delay_s=delay, process_alive_at_kill=alive)
    p.wait()
    (Path(str(dir) + f".{mode}.log")).write_text("\n".join(lines) + "\n")
    keep = [l for l in lines if l.startswith(("COMMIT", "READ", "RESUME", "DONE", "ERROR"))]
    return dict(returncode=p.returncode, killed=killed, commits_seen=commits, key_lines=keep)


def load(dir):
    with h5py.File(Path(dir) / "maps.h5", "r") as f:
        return dict(map=f["map"][...], hits=f["hits"][...], weight=f["weight_sum"][...],
                    state=int(f["run_state"][0]), done=f["block_completed"][...],
                    verified=f["block_hits_verified"][...], modes=[m.decode() if isinstance(m, bytes) else m
                                                                   for m in f["detector_hwp_modes"][...]])


def compare(a, b):
    ma, mb = a["map"], b["map"]
    masks = bool(np.array_equal(np.isfinite(ma), np.isfinite(mb)))
    v = np.isfinite(ma) & np.isfinite(mb)
    err = max(float(np.abs(ma[s, k][v[s, k]] - mb[s, k][v[s, k]]).max() / np.abs(mb[s, k][v[s, k]]).max())
              for s in range(ma.shape[0]) for k in range(3))
    return dict(masks_equal=masks, hits_equal=bool(np.array_equal(a["hits"], b["hits"])),
                weight_equal=bool(np.array_equal(a["weight"], b["weight"])), max_over_max=err,
                run_state=a["state"], all_done=bool(a["done"].all()), all_verified=bool(a["verified"].all()),
                modes=a["modes"])


results = {"project": project, "delays": delays}
results["reference"] = run(out / "reference", "fresh")
ref = load(out / "reference")
for delay in delays:
    name = f"kill_{delay:g}s"
    r = dict(fresh=run(out / name, "fresh", delay))
    if r["fresh"]["killed"] is not None and (out / name / "maps.h5").exists():
        r["resume"] = run(out / name, "resume")
        try:
            r["compare"] = compare(load(out / name), ref)
        except Exception as e:  # unreadable after resume: report
            r["compare"] = dict(error=repr(e)[:300])
    results[name] = r
    print(name, json.dumps(r.get("resume", {}).get("key_lines", [])), r.get("compare"), flush=True)
(out / "kill_results.json").write_text(json.dumps(results, indent=1))
print("written", out / "kill_results.json")
