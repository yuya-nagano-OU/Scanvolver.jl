"""R2 GPU window driver.

Waits until the pair campaign is paused and idle (PAUSE present, no running or
claimed job), then on otherwise idle GPUs runs, in order:
  1. test_detector_pair_parallel.jl (two GPUs),
  2. the documentation GPU example with the pinned numerical environment,
  3. the practical-size timing cases, one at a time on GPU 0 (GPU 1 idle).
GPU memory of our processes is sampled with nvidia-smi every 0.5 s, RSS from /proc.
Finally removes the campaign PAUSE file so stage C/D continue. Never kills anything.
"""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys, threading, time

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/r2_perf')
CAMPAIGN = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
WORK = Path('/home/penzias/scanvolver_finish_20261210')
SCI = Path('/home/penzias/scanvolver_pair_science_a215b37_20261210')
JULIA = '/home/penzias/.juliaup/bin/julia'
ENV = 'validation/gpu_pointing_geometry'
SRC512 = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/ringd_mixed_precision_20261206/inputs')
WARM = Path('/home/penzias/scanvolver_gpu_geometry_results_20261201/harmonics_only')
CASES = [('qpair', 'Float32', 3), ('none', 'Float32', 3), ('qpair', 'Float64', 2), ('none', 'Float64', 2)]


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(state):
    p = ROOT / 'driver.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(p)


def copy(src, dst):
    assert not dst.exists(), dst
    shutil.copyfile(src, dst)
    assert dst.stat().st_nlink == 1 and not dst.is_symlink() and sha(src) == sha(dst)
    return sha(dst)


def descendants(pid):
    out = subprocess.run(['ps', '-e', '-o', 'pid=,ppid='], capture_output=True, text=True).stdout
    pairs = [tuple(map(int, l.split())) for l in out.strip().splitlines()]
    tree, frontier = {pid}, [pid]
    while frontier:
        parent = frontier.pop()
        for c, pp in pairs:
            if pp == parent and c not in tree:
                tree.add(c)
                frontier.append(c)
    return tree


def sample(proc, path, stop):
    with open(path, 'w') as out:
        out.write('time,gpu_used_mib_our_processes,rss_kib_tree\n')
        while not stop.is_set():
            tree = descendants(proc.pid)
            q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
            gpu = sum(int(m) for p, m in (l.split(',') for l in q.strip().splitlines() if l.strip())
                      if int(p) in tree)
            rss = 0
            for p in tree:
                try:
                    for line in open('/proc/%d/status' % p):
                        if line.startswith('VmRSS:'):
                            rss += int(line.split()[1])
                except OSError:
                    pass
            out.write('%.3f,%d,%d\n' % (time.time(), gpu, rss))
            out.flush()
            stop.wait(0.5)


def run(name, cmd, cwd, devices, state):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, OPENBLAS_NUM_THREADS='1')
    log = ROOT / 'logs' / (name + '.log')
    started = time.time()
    state['steps'][name] = dict(status='running', started_unix=started, command=cmd, devices=devices)
    save(state)
    with log.open('x') as f:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        state['steps'][name]['pid'] = proc.pid
        save(state)
        stop = threading.Event()
        t = threading.Thread(target=sample, args=(proc, ROOT / 'logs' / (name + '_resources.csv'), stop))
        t.start()
        code = proc.wait()
        stop.set()
        t.join()
    state['steps'][name].update(status='done' if code == 0 else 'failed', exit_code=code,
                                wall_seconds=time.time() - started)
    save(state)
    return code


def window_ready():
    if not (CAMPAIGN / 'PAUSE').exists():
        return False
    jobs = json.loads((CAMPAIGN / 'campaign.json').read_text())['jobs']
    return not any(j['status'] in ('running', 'claimed') for j in jobs.values())


def main():
    assert not (ROOT / 'driver.json').exists()
    for d in ('inputs', 'warm_inputs', 'logs', 'runs'):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    state = dict(status='setup', pid=os.getpid(), steps={})
    inputs = {n: copy(SRC512 / n, ROOT / 'inputs' / n) for n in ('sky_alm.h5', 'beam_alm.h5', 'baseline_config.toml')}
    warm = {n: copy(WARM / n, ROOT / 'warm_inputs' / n) for n in ('sky_alm.h5', 'beam_alm.h5')}
    diff = subprocess.run(['git', '-C', str(WORK), 'diff', '--quiet', 'a215b3702b19b848674119ff5de1649341b4b51a',
                           'HEAD', '--', 'src', 'ext'])
    assert diff.returncode == 0, 'worktree numerical source differs from a215b37'
    state.update(input_sha256=inputs, warm_sha256=warm, status='waiting_for_gpu_window',
                 work_head=subprocess.check_output(['git', '-C', str(WORK), 'rev-parse', 'HEAD'], text=True).strip())
    save(state)
    while not window_ready():
        time.sleep(20)
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                       capture_output=True, text=True).stdout.strip()
    state.update(status='running', window_start_unix=time.time(), other_gpu_processes_at_start=q)
    save(state)
    run('pair_parallel_test', [JULIA, '-t', '2', '--project=' + ENV,
        ENV + '/test_detector_pair_parallel.jl', str(ROOT / 'pair_parallel_test')], WORK, '0,1', state)
    run('docs_gpu_example', [JULIA, '--project=' + ENV, 'docs/examples/hwp_workflow.jl',
        str(ROOT / 'docs_gpu_example')], WORK, '0', state)
    for mode, precision, repeats in CASES:
        run('perf_%s_%s' % (mode, precision), [JULIA, '-t', '4', '--project=' + ENV,
            str(ROOT / 'scripts/perf_case.jl'), mode, precision, str(repeats)], SCI, '0', state)
    (CAMPAIGN / 'PAUSE').unlink()
    state.update(status='complete', finished_unix=time.time(), campaign_unpaused=True)
    save(state)


if __name__ == '__main__':
    main()
