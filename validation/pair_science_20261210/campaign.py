"""Two-GPU queue for the matched-pair campaign (R4).

One job per GPU at a time, in priority order. If ROOT/PAUSE exists, no new job
starts (running jobs continue). Source/input SHA256 are verified before and after
every run. Never overwrites outputs; never kills other processes.
"""
from pathlib import Path
import hashlib, json, os, subprocess, sys, threading, time

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
REPO = Path('/home/penzias/scanvolver_pair_science_a215b37_20261210')
JULIA = '/home/penzias/.juliaup/bin/julia'
ENV = 'validation/gpu_pointing_geometry'
META = json.loads((ROOT / 'setup.json').read_text())
LOCK = threading.Lock()


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify():
    actual = dict((str(p.relative_to(REPO)), sha(p)) for folder in ('src', 'ext')
                  for p in sorted((REPO / folder).rglob('*')) if p.is_file())
    assert actual == META['source_sha256'], 'source changed'
    for name, digest in META['input_sha256'].items():
        assert sha(ROOT / 'inputs' / name) == digest, name
    for name, digest in META['config_sha256'].items():
        assert sha(ROOT / 'configs' / name) == digest, name
    assert sha(REPO / ENV / 'Manifest.toml') == META['manifest_sha256']


def save(state):
    with LOCK:
        p = ROOT / 'campaign.json'
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(p)


def run(case, device, state):
    verify()
    dest = ROOT / 'runs' / case
    cmd = [JULIA, '-t', '4', '--project=' + ENV, str(ROOT / 'scripts/run_pair_science.jl'),
           str(ROOT / 'configs' / (case + '.toml')), str(ROOT / 'inputs'), str(dest)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), OPENBLAS_NUM_THREADS='1',
               JULIA_NUM_THREADS='4')
    started = time.time()
    with LOCK:
        state['jobs'][case].update(status='running', device=device, started_unix=started)
    save(state)
    with (ROOT / 'logs' / (case + '.log')).open('x') as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        with LOCK:
            state['jobs'][case]['pid'] = proc.pid
        save(state)
        code = proc.wait()
    verify()
    with LOCK:
        state['jobs'][case].update(status='done' if code == 0 else 'failed', exit_code=code,
                                   wall_seconds=time.time() - started, output=str(dest),
                                   command=cmd)
    save(state)


def worker(device, order, state):
    while True:
        while (ROOT / 'PAUSE').exists():
            time.sleep(20)
        with LOCK:
            pending = [c for c in order if state['jobs'][c]['status'] == 'pending']
            if not pending:
                return
            case = pending[0]
            state['jobs'][case]['status'] = 'claimed'
        try:
            run(case, device, state)
        except Exception as exc:
            with LOCK:
                state['jobs'][case].update(status='error', error=repr(exc))
            save(state)


def main():
    order = sys.argv[1].split(',')
    devices = [int(x) for x in sys.argv[2].split(',')]
    assert not (ROOT / 'campaign.json').exists(), 'campaign already started'
    (ROOT / 'runs').mkdir(exist_ok=True)
    for case in order:
        assert (ROOT / 'configs' / (case + '.toml')).is_file(), case
        assert not (ROOT / 'runs' / case).exists(), case
    verify()
    state = dict(status='running', pid=os.getpid(), started_unix=time.time(), commit=META['commit'],
                 order=order, devices=devices,
                 jobs=dict((c, dict(status='pending')) for c in order))
    save(state)
    threads = [threading.Thread(target=worker, args=(d, order, state)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with LOCK:
        failed = [c for c in order if state['jobs'][c]['status'] != 'done']
        state.update(status='complete' if not failed else 'finished_with_failures',
                     failed=failed, finished_unix=time.time())
    save(state)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
