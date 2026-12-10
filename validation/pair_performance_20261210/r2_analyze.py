"""R2 analysis: practical-size timing/memory, Float32-vs-Float64 map error on the
five complete rings, run-to-run determinism, automatic-plan comparison and regression
against the 2026-12-06 single-detector maps (same inputs, same fixed plan).

Reads only finished outputs. Timings come from the START/END lines that
perf_case.jl prints around each run (report.toml is only written when every run of
a case passed its checks; several cases stopped at a script check after their
fixed-plan runs had passed, see notes). An automatic plan is comparable only when
its blocks are the same whole rings as the fixed plan.
"""
from pathlib import Path
import csv, hashlib, json, re, tomllib
import numpy as np
import h5py
import healpy as hp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/r2_perf')
OLD = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/ringd_mixed_precision_20261206')
RINGS = [1, 256, 1024, 1792, 2047]
NSIDE = 512
import sys
OUT = ROOT / ('report_' + (sys.argv[1] if len(sys.argv) > 1 else 'final'))   # never overwrite
MODES, PRECS, SUFFIXES = ('qpair', 'none'), ('Float32', 'Float64'), ('', '_rerun2')


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ring_slices():
    out = []
    for r in RINGS:
        start, n, _, _, _ = hp.ringinfo(NSIDE, np.array([r]))
        out.append((r, int(start[0]), int(start[0] + n[0])))
    return out


def read_rings(path):
    sl = ring_slices()
    with h5py.File(path, 'r') as f:
        hits = np.concatenate([f['hits'][a:b] for _, a, b in sl])
        wsum = np.concatenate([f['weight_sum'][a:b] for _, a, b in sl])
        m = np.concatenate([f['map'][:, :, a:b] for _, a, b in sl], axis=2)
        attrs = dict((k, str(f.attrs[k])) for k in ('detector_pair', 'precision') if k in f.attrs)
        selected = int(f['block_selected_hits'][()].sum())
        completed = (np.nonzero(f['block_completed'][()])[0] + 1).tolist()
    return dict(hits=hits, weight_sum=wsum, map=m, attrs=attrs, slices=sl, selected_hits=selected,
                completed_blocks=completed)


def windows(log):
    w = {}
    for line in Path(log).read_text().splitlines():
        m = re.match(r'(START|END) (\w+) (\d+) ([0-9.e+]+)', line)
        if m:
            w.setdefault((m.group(2), int(m.group(3))), {})[m.group(1)] = float(m.group(4))
    return w


def peaks(csvpath, t0, t1):
    a = np.loadtxt(csvpath, delimiter=',', skiprows=1, ndmin=2)
    sel = (a[:, 0] >= t0) & (a[:, 0] <= t1)
    return float(a[sel, 1].max()) / 1024, float(a[sel, 2].max()) / 1024 ** 2, int(sel.sum())


def plan_info(d):
    p = tomllib.loads((d / 'plans.toml').read_text())
    out = {}
    for lab in ('fixed', 'auto'):
        o = p[lab]['options']
        b = o['execution_plan']['blocks']
        out[lab] = dict(l_tile=o['l_tile'], sky_batch_size=o['sky_batch_size'], chunk_capacity=o['chunk_capacity'],
                        workspace_mib=o['workspace_limit'] / 2 ** 20, max_pixels=o.get('max_pixels'),
                        nblocks=len(b), whole_rings=all(x[0] == x[1] == i + 1 for i, x in enumerate(b)),
                        estimated_peak_gib=p[lab]['metadata']['estimated_peak_bytes'] / 2 ** 30)
    return out


def relerr(a, b):
    """per sky and Stokes: rms(a-b)/rms(b) and max|a-b|/max|b| over the given pixels"""
    d = a - b
    rms = np.sqrt(np.mean(d ** 2, axis=-1)) / np.maximum(np.sqrt(np.mean(b ** 2, axis=-1)), 1e-300)
    mx = np.max(np.abs(d), axis=-1) / np.maximum(np.max(np.abs(b), axis=-1), 1e-300)
    return rms, mx


def main():
    OUT.mkdir(exist_ok=False)
    driver = json.loads((ROOT / 'driver.json').read_text())
    final = json.loads((ROOT / 'final.json').read_text()) if (ROOT / 'final.json').exists() else dict(steps={})
    steps = dict(driver['steps'], **final['steps'])
    summary = dict(input_sha256=driver['input_sha256'], script_sha256=sha(Path(__file__)),
                   steps=dict((k, dict((x, v.get(x)) for x in ('status', 'exit_code', 'wall_seconds', 'devices')))
                              for k, v in steps.items()),
                   perf_script=dict(v1_sha256=sha(ROOT / 'scripts/perf_case_v1_attrbug.jl'),
                                    v2_sha256=sha(ROOT / 'scripts/perf_case.jl')),
                   notes=[
                       'perf_none_Float32 (v1 script) stopped after fixed_1 at the detector_pair attribute check, '
                       'which single-detector output does not carry; fixed_1 itself completed and is included.',
                       'perf_qpair_Float64 and perf_none_Float64 stopped after their auto run at the block check: '
                       'the automatic Float64 plan splits rings (max_pixels 1068, 3560 blocks), so block indices '
                       '1,256,1024,1792,2047 select other pixels. Fixed-plan runs passed all checks.'])
    for name in ('pair_parallel_test', 'pair_parallel_test_v2'):
        chk = ROOT / name / 'checks.toml'
        if chk.exists():
            summary[name] = tomllib.loads(chk.read_text())
    rows, maps, plans = [], {}, {}
    for mode in MODES:
        for prec in PRECS:
            for suf in SUFFIXES:
                d = ROOT / 'runs' / ('%s_%s%s' % (mode, prec, suf))
                log = ROOT / 'logs' / ('perf_%s_%s%s.log' % (mode, prec, suf))
                if not (d / 'plans.toml').exists() or not log.exists():
                    continue
                info = plan_info(d)
                plans['%s_%s%s' % (mode, prec, suf)] = info
                for (label, k), t in sorted(windows(log).items()):
                    if 'END' not in t:
                        continue
                    run = read_rings(d / ('%s_%d' % (label, k)) / 'maps.h5')
                    gpu, rss, n = peaks(ROOT / 'logs' / ('perf_%s_%s%s_resources.csv' % (mode, prec, suf)),
                                        t['START'], t['END'])
                    comparable = info[label]['whole_rings'] and run['completed_blocks'] == RINGS
                    wall = t['END'] - t['START']
                    rows.append(dict(mode=mode, precision=prec, output=d.name, plan=label, repeat=k,
                                     wall_seconds=wall, selected_hits=run['selected_hits'],
                                     seconds_per_million_hits=wall / run['selected_hits'] * 1e6,
                                     same_five_rings=comparable, sampled_gpu_peak_gib=gpu,
                                     sampled_rss_peak_gib=rss, samples=n, **info[label]))
                    if comparable:
                        maps.setdefault((mode, prec), {})['%s%s_%d' % (label, suf, k)] = run
    with open(OUT / 'r2_timing.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    summary['timing'] = rows
    summary['plans'] = plans
    agg = {}
    for mode in MODES:
        for prec in PRECS:
            fx = [x for x in rows if x['mode'] == mode and x['precision'] == prec and x['plan'] == 'fixed']
            au = [x for x in rows if x['mode'] == mode and x['precision'] == prec and x['plan'] == 'auto']
            if fx:
                w = [x['wall_seconds'] for x in fx]
                agg['%s_%s' % (mode, prec)] = dict(
                    fixed_median=float(np.median(w)), fixed_min=min(w), fixed_max=max(w), n_fixed=len(w),
                    fixed_gpu_peak_gib_max=max(x['sampled_gpu_peak_gib'] for x in fx),
                    fixed_rss_peak_gib_max=max(x['sampled_rss_peak_gib'] for x in fx),
                    auto=[dict(wall_seconds=x['wall_seconds'], same_five_rings=x['same_five_rings'],
                               seconds_per_million_hits=x['seconds_per_million_hits'],
                               gpu_peak_gib=x['sampled_gpu_peak_gib'], l_tile=x['l_tile'],
                               sky_batch_size=x['sky_batch_size'], max_pixels=x['max_pixels'],
                               nblocks=x['nblocks']) for x in au],
                    fixed_seconds_per_million_hits=float(np.median([x['seconds_per_million_hits'] for x in fx])))
    summary['timing_aggregate'] = agg
    summary['reference_20261206_single_detector'] = dict(
        native32_pipeline_s=60.55, mixed32_pipeline_s=60.78, reference64_pipeline_s=116.16,
        native32_gpu_peak_gib=15.67, mixed32_gpu_peak_gib=15.61, reference64_gpu_peak_gib=30.51,
        source='ringd_mixed_precision_20261206/report.md (one run each; same inputs and fixed plan)')
    # map checks
    checks = {}
    for (mode, prec), runs in maps.items():
        keys = sorted(runs)
        ref = runs['fixed_1']
        c = dict(ring_pixels=int(ref['hits'].size), ring_hits=int(ref['hits'].sum()),
                 weight_over_hits=float(ref['weight_sum'].sum() / ref['hits'].sum()), attrs=ref['attrs'])
        for lab in keys:
            if lab == 'fixed_1':
                continue
            o = runs[lab]
            rms, mx = relerr(o['map'], ref['map'])
            c['vs_' + lab] = dict(hits_equal=bool(np.array_equal(o['hits'], ref['hits'])),
                                  bitwise_equal=bool(np.array_equal(o['map'], ref['map'])),
                                  max_rel_rms=float(rms.max()), max_rel_maxabs=float(mx.max()))
        checks['%s_%s' % (mode, prec)] = c
    if ('qpair', 'Float64') in maps and ('none', 'Float64') in maps:
        checks['qpair_vs_none_hits_equal'] = bool(np.array_equal(maps[('qpair', 'Float64')]['fixed_1']['hits'],
                                                                 maps[('none', 'Float64')]['fixed_1']['hits']))
    prec_rows = []
    for mode in MODES:
        if (mode, 'Float32') not in maps or (mode, 'Float64') not in maps:
            continue
        a, b = maps[(mode, 'Float32')]['fixed_1'], maps[(mode, 'Float64')]['fixed_1']
        assert np.array_equal(a['hits'], b['hits'])
        off = 0
        for r, lo, hi in a['slices']:
            n = hi - lo
            rms, mx = relerr(a['map'][:, :, off:off + n], b['map'][:, :, off:off + n])
            for k, s in enumerate('IQU'):
                prec_rows.append(dict(mode=mode, ring=r, stokes=s, rel_rms_median_sky=float(np.median(rms[:, k])),
                                      rel_rms_max_sky=float(rms[:, k].max()), rel_maxabs_max_sky=float(mx[:, k].max())))
            off += n
        rms, mx = relerr(a['map'], b['map'])
        checks['%s_F32_vs_F64_all_rings' % mode] = dict(
            rel_rms_all_iqu_max_sky=float(np.sqrt(np.sum((a['map'] - b['map']) ** 2, axis=(1, 2)) /
                                                  np.sum(b['map'] ** 2, axis=(1, 2))).max()),
            rel_rms_per_stokes_max_sky=dict(zip('IQU', map(float, rms.max(axis=0)))))
    if prec_rows:
        with open(OUT / 'r2_f32_vs_f64_rings.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(prec_rows[0]))
            wr.writeheader(); wr.writerows(prec_rows)
    for prec, old in (('Float64', 'reference64'), ('Float32', 'mixed32')):
        if ('none', prec) in maps and (OLD / old / 'report.toml').exists():
            a = maps[('none', prec)]['fixed_1']
            b = read_rings(OLD / old / 'case' / 'maps.h5')
            rms, mx = relerr(a['map'], b['map'])
            checks['regression_none_%s_vs_20261206_%s' % (prec, old)] = dict(
                hits_equal=bool(np.array_equal(a['hits'], b['hits'])),
                weight_equal=bool(np.array_equal(a['weight_sum'], b['weight_sum'])),
                bitwise_equal=bool(np.array_equal(a['map'], b['map'])),
                max_rel_rms=float(rms.max()), max_rel_maxabs=float(mx.max()),
                old_source_commit=tomllib.loads((OLD / old / 'report.toml').read_text())['source_commit'])
    summary['map_checks'] = checks
    summary['f32_vs_f64_rings'] = prec_rows
    # figures
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    labs = list(agg)
    x = np.arange(len(labs))
    med = [agg[k]['fixed_median'] for k in labs]
    lo = [agg[k]['fixed_median'] - agg[k]['fixed_min'] for k in labs]
    hi = [agg[k]['fixed_max'] - agg[k]['fixed_median'] for k in labs]
    from matplotlib.patches import Patch
    ax.bar(x - .18, med, .36, yerr=[lo, hi], capsize=3, color='tab:blue')
    for i, k in enumerate(labs):
        for au in agg[k]['auto']:
            ax.bar(x[i] + .18, au['wall_seconds'], .36, color='tab:orange' if au['same_five_rings'] else 'none',
                   edgecolor='tab:orange', hatch=None if au['same_five_rings'] else '//')
    handles = [Patch(color='tab:blue', label='fixed plan l_tile 4, sky batch 2 (median, min-max)'),
               Patch(color='tab:orange', label='automatic plan, same 5 rings'),
               Patch(facecolor='none', edgecolor='tab:orange', hatch='//',
                     label='automatic plan, rings split (3560 blocks; other pixels, not comparable)')]
    for v, lab in ((60.78, '2026-12-06 single F32'), (116.16, '2026-12-06 single F64')):
        ax.axhline(v, ls='--', lw=1, color='0.4')
        ax.text(-.45, v + 2, lab, fontsize=7, color='0.3')
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel('pipeline wall after warmup [s]')
    ax.set_title('nside512/lmax1024, 1 yr 5 Hz, 21 skies, ideal HWP 46 rpm, 5 complete rings, GPU0 only', fontsize=9)
    ax.legend(handles=handles, fontsize=7, loc='upper left')
    fig.savefig(OUT / 'r2_timing.png', dpi=130); plt.close(fig)
    if prec_rows:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, sharey=True)
        for ax, s in zip(axes, 'IQU'):
            for mode, mk, col in (('qpair', 'o-', 'tab:blue'), ('none', 's--', 'tab:green')):
                rr = [x for x in prec_rows if x['mode'] == mode and x['stokes'] == s]
                if rr:
                    lab = 'qpair (matched pair)' if mode == 'qpair' else 'none (single detector)'
                    ax.semilogy([x['ring'] for x in rr], [x['rel_rms_max_sky'] for x in rr], mk, color=col,
                                label=lab + ', max over 21 skies')
                    ax.semilogy([x['ring'] for x in rr], [x['rel_rms_median_sky'] for x in rr], mk, color=col,
                                alpha=.35, label=lab + ', median')
            ax.set_title('Stokes ' + s); ax.set_xlabel('ring index')
        axes[0].set_ylabel('relative RMS of Float32 - Float64 map')
        axes[0].legend(fontsize=7)
        fig.savefig(OUT / 'r2_f32_vs_f64_rings.png', dpi=130); plt.close(fig)
    (OUT / 'r2_summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    print(json.dumps(dict(timing=agg, checks=checks), default=str, indent=1)[:6000])


if __name__ == '__main__':
    main()
