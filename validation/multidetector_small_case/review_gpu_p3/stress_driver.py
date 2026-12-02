"""Claude review of Codex P3 (eca264a): repeated SIGKILL of the synthetic checkpoint writer.

    python -I stress_driver.py JULIA PROJECT OUTPUT_DIR VARIANT TRIALS NPIX NDET NSKY BLOCK SEED

Each trial starts stress_writer.jl on the same file (create, then resume), waits for
its first commit, sleeps a random 0.05-3 s and sends SIGKILL, then runs
stress_check.jl. A failed check is recorded and the next trial starts a new file
(so the number of corrupted files is counted); a completed file is also replaced. Writes OUTPUT_DIR/stress_<VARIANT>.json.
"""
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

julia, project, out, variant, trials, npix, ndet, nsky, block, seed = sys.argv[1:11]
here = Path(__file__).parent
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(int(seed))
dims = [npix, ndet, nsky, block]
base = [julia, "--startup-file=no", f"--project={project}"]
files, path, records = 0, None, []


def new_file():
    global files, path
    files += 1
    path = out / f"{variant}_{files}.h5"
    assert not path.exists()


new_file()
for trial in range(int(trials)):
    delay = rng.uniform(0.05, 3.0)
    p = subprocess.Popen(base + [str(here / "stress_writer.jl"), str(path), variant] + dims,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    commits, killed, first_block, tail = 0, False, None, []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-3:]
        if line.startswith("COMMIT "):
            commits += 1
            if commits == 1:
                first_block = int(line.split()[1])
                time.sleep(delay)          # the writer keeps going; its lines wait in the pipe
                if p.poll() is None:
                    os.kill(p.pid, signal.SIGKILL)
                    killed = True
    p.wait()
    c = subprocess.run(base + [str(here / "stress_check.jl"), str(path)] + dims, capture_output=True, text=True)
    check = (c.stdout.strip().splitlines() or ["CHECK failed: no output " + c.stderr[-200:]])[-1]
    rec = dict(trial=trial, file=path.name, delay_s=round(delay, 3), killed=killed, first_block=first_block,
               commits_in_trial=commits, check=check, writer_tail=tail if not killed else None)
    records.append(rec)
    print(json.dumps(rec), flush=True)
    if not check.startswith("CHECK ok") or "ALL DONE" in " ".join(tail):
        new_file()   # corrupted, or completed: continue the trials on a new file
summary = dict(variant=variant, dims=dict(npix=int(npix), ndet=int(ndet), nsky=int(nsky), block=int(block)),
               trials=len(records), killed=sum(r["killed"] for r in records),
               failed_checks=sum(not r["check"].startswith("CHECK ok") for r in records), files=files, records=records)
(out / f"stress_{variant}.json").write_text(json.dumps(summary, indent=1))
print("summary", {k: summary[k] for k in ("variant", "trials", "killed", "failed_checks", "files")})
