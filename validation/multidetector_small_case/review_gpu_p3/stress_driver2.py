"""Claude review of Codex P3 (eca264a): repeated SIGKILL of the synthetic checkpoint writer (v2).

    python -I stress_driver2.py JULIA PROJECT OUTPUT_DIR VARIANT TRIALS NPIX NDET NSKY BLOCK SEED

Each trial starts stress_writer2.jl on the current file (create, or resume the first
uncommitted block), waits for its first commit, sleeps a random 0.05-3 s and sends
SIGKILL, then runs stress_check2.jl (full-dataset reads and committed values).
Outcomes per trial:
- "ok": the writer committed and the check passed;
- "check_failed": the file is unreadable or committed data changed;
- "resume_failed": the writer could not write at all, i.e. the PREVIOUS kill left
  a file that cannot be resumed (its first error line is recorded).
After check_failed or resume_failed the next trial starts a new file (the broken file
is kept). A completed file that passes the check is deleted to save disk.
Writes OUTPUT_DIR/stress2_<VARIANT>.json.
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
    p = subprocess.Popen(base + [str(here / "stress_writer2.jl"), str(path), variant] + dims,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    commits, killed, first_block, lines = 0, False, None, []
    for line in p.stdout:
        lines.append(line.rstrip())
        if line.startswith("COMMIT "):
            commits += 1
            if commits == 1:
                first_block = int(line.split()[1])
                time.sleep(delay)
                if p.poll() is None:
                    os.kill(p.pid, signal.SIGKILL)
                    killed = True
    p.wait()
    finished = any(l == "ALL DONE" for l in lines)
    if not killed and not finished:
        outcome = "resume_failed"
        error = [l for l in lines if "ERROR" in l or "overflow" in l or "Error" in l][:3]
        check = None
    else:
        error = None
        c = subprocess.run(base + [str(here / "stress_check2.jl"), str(path)] + dims, capture_output=True, text=True)
        check = (c.stdout.strip().splitlines() or ["CHECK failed: no output " + c.stderr[-200:]])[-1]
        outcome = "ok" if check.startswith("CHECK ok") else "check_failed"
    rec = dict(trial=trial, file=path.name, delay_s=round(delay, 3), killed=killed, finished=finished,
               first_block=first_block, commits_in_trial=commits, outcome=outcome, check=check, writer_error=error)
    records.append(rec)
    print(json.dumps(rec), flush=True)
    if outcome != "ok":
        new_file()
    elif finished:
        path.unlink()
        new_file()
summary = dict(variant=variant, dims=dict(npix=int(npix), ndet=int(ndet), nsky=int(nsky), block=int(block)),
               trials=len(records), kills=sum(r["killed"] for r in records),
               outcomes={k: sum(r["outcome"] == k for r in records) for k in ("ok", "check_failed", "resume_failed")},
               files=files, records=records)
(out / f"stress2_{variant}.json").write_text(json.dumps(summary, indent=1))
print("summary", {k: summary[k] for k in ("variant", "trials", "kills", "outcomes", "files")})
