"""Create ROOT/PAUSE once the given job has left 'pending' (claimed by a worker).

The campaign queue then starts no new job; running jobs continue. Used to free
both GPUs for the R2 checks between campaign stages. Never kills anything.
usage: python3 pause_after.py JOB_NAME
"""
from pathlib import Path
import json, sys, time, datetime

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
job = sys.argv[1]
while True:
    state = json.loads((ROOT / 'campaign.json').read_text())
    if state['jobs'][job]['status'] != 'pending':
        break
    time.sleep(10)
(ROOT / 'PAUSE').write_text('paused after %s was claimed at %s\n' % (job, datetime.datetime.now().isoformat()))
print('PAUSE created', datetime.datetime.now().isoformat(), flush=True)
