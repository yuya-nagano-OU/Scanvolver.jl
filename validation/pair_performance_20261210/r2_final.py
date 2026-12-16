"""Final GPU window after the pair campaign (R2 follow-up and R7 regression).

1. When no campaign job is pending and at most one is running, run the package
   test suite (validation/gpu_pointing_geometry/test_package.jl, i.e.
   Pkg.test(allow_reresolve=false)) on the free GPU of the finishing campaign.
2. When the campaign is idle, run one at a time with no other own GPU work:
   the none/Float32 timing rerun (fixed perf_case.jl v2, output suffix rerun2,
   GPU 0) and the fixed two-GPU pair test into a new directory (GPUs 0 and 1).
New output paths only; never kills anything; records state in final.json.
"""
from pathlib import Path
import json, os, subprocess, threading, time

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/r2_perf')
CAMPAIGN = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
WORK = Path('/home/penzias/scanvolver_finish_20261210')
SCI = Path('/home/penzias/scanvolver_pair_science_a215b37_20261210')
JULIA = '/home/penzias/.juliaup/bin/julia'
ENV = 'validation/gpu_pointing_geometry'
STATE = ROOT / 'final.json'


def save(state):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(STATE)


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
    with open(path, 'x') as out:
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
    started = time.time()
    state['steps'][name] = dict(status='running', started_unix=started, command=cmd, devices=devices, cwd=str(cwd))
    save(state)
    with (ROOT / 'logs' / (name + '.log')).open('x') as f:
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


def jobs():
    return json.loads((CAMPAIGN / 'campaign.json').read_text())['jobs']


def main():
    assert not STATE.exists()
    state = dict(status='waiting_tail', pid=os.getpid(), steps={})
    save(state)
    while True:
        j = jobs()
        pending = [k for k, v in j.items() if v['status'] in ('pending', 'claimed')]
        running = [v for v in j.values() if v['status'] == 'running']
        if not pending and len(running) <= 1:
            break
        time.sleep(20)
    busy = {str(v.get('device')) for v in running}
    free = '0' if '0' not in busy else '1'
    state.update(status='package_test', package_test_device=free,
                 campaign_running_at_start=[v.get('device') for v in running])
    save(state)
    run('package_test', [JULIA, '--project=' + ENV, ENV + '/test_package.jl'], WORK, free, state)
    state['status'] = 'waiting_idle'
    save(state)
    while any(v['status'] in ('running', 'claimed', 'pending') for v in jobs().values()):
        time.sleep(20)
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                       capture_output=True, text=True).stdout.strip()
    state.update(status='running_idle_window', idle_window_unix=time.time(), other_gpu_processes_at_start=q)
    save(state)
    run('perf_none_Float32_rerun2', [JULIA, '-t', '4', '--project=' + ENV,
        str(ROOT / 'scripts/perf_case.jl'), 'none', 'Float32', '3', 'rerun2'], SCI, '0', state)
    run('pair_parallel_test_v2', [JULIA, '-t', '2', '--project=' + ENV,
        ENV + '/test_detector_pair_parallel.jl', str(ROOT / 'pair_parallel_test_v2')], WORK, '0,1', state)
    state.update(status='complete', finished_unix=time.time())
    save(state)


if __name__ == '__main__':
    main()
