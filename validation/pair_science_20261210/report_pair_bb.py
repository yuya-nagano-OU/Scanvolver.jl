"""Collect per-case pair BB analyses into tables and figures (R4).

C_ell^BB in uK^2 throughout (not D_ell). Missing cases are skipped and listed.
"""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
CASES = dict(A_qpair_ideal='qpair, ideal HWP 46 rpm (main)', B_qpair_none='qpair, no HWP',
             C_single_ideal='single detector, ideal HWP', D_qpair2_ideal='2 trajectories x qpair (4 analyzers), ideal HWP')
GROUPS = [('CMB (10 seeds)', ['cmb_seed%02d' % k for k in range(10)]),
          ('FG402 full', ['fg402_full']), ('FG402 I-only', ['fg402_I_only']), ('FG402 P-only', ['fg402_P_only']),
          ('CMB00+FG402', ['cmb00_plus_fg402']), ('CMB00 I-only', ['cmb00_I_only']), ('CMB00 P-only', ['cmb00_P_only']),
          ('tensor r=1 t0', ['tensor_r1_t0']), ('tensor r=1 t1', ['tensor_r1_t1'])]
REFS = [(1e-8, 'r=1e-8 (wish)', 'k'), (6.5e-6 / 22, '2.95e-7 (6.5e-6/22)', 'tab:gray'), (6.5e-6, '6.5e-6 per effect', 'tab:brown')]
import sys
TAG = sys.argv[1] if len(sys.argv) > 1 else 'final'   # interim runs use their own tag; never overwrite
OUT = ROOT / ('report_' + TAG)
FIG = ROOT / ('figures_' + TAG)


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load():
    data = {}
    for case in CASES:
        d = ROOT / 'analysis' / case
        if (d / 'analysis.json').exists():
            res = json.loads((d / 'analysis.json').read_text())
            g = d / 'gain_diagnostic.json'
            res['gain_diagnostic'] = json.loads(g.read_text()) if g.exists() else None
            data[case] = (res, np.load(d / 'curves.npz'))
    return data


def fig_gain(case, res):
    gd = res['gain_diagnostic']
    if gd is None:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, sharey=True)
    for ax, X in zip(axes, 'TEB'):
        for s, col in (('cmb_seed00', 'tab:blue'), ('fg402_full', 'tab:red'), ('tensor_r1_t1', 'tab:green'),
                       ('cmb00_plus_fg402', 'tab:purple')):
            band = gd['skies'][s]['harmonic'][X]
            if not band:
                continue
            labs = list(band)
            ax.plot(range(len(labs)), [band[b]['g'] for b in labs], 'o-', color=col, label=s)
            ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=8)
        ax.axhline(2.0 ** -24, color='k', ls=':', lw=1, label='Float32 unit roundoff 2^-24')
        ax.axhline(0, color='0.5', lw=.5)
        ax.set_title('%s: g = sum(2l+1)C(X64,dX) / sum(2l+1)C(X64)' % X, fontsize=9)
        ax.set_xlabel('multipole band')
    axes[0].set_ylabel('effective gain of Float32 error')
    axes[0].legend(fontsize=7)
    fig.suptitle('Coherent (gain-like) part of M32 - M64, %s' % CASES[case], fontsize=10)
    p = FIG / ('gain_%s.png' % case)
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def table(data):
    rows = []
    for case, (res, _) in data.items():
        for gname, skies in GROUPS:
            for key in ('pipeline_l2_200', 'gauss_l2_200', 'pipeline_l2_30', 'pipeline_l30_200'):
                vals = [res['skies'][s]['projections'][key] for s in skies]
                per_ell = [res['skies'][s]['per_ell_l2_200'] for s in skies]
                tot = np.array([v['total_shift'] for v in vals])
                rows.append(dict(case=case, group=gname, projection=key, n=len(skies),
                                 total_shift_mean=float(tot.mean()),
                                 total_shift_std=float(tot.std(ddof=1)) if len(tot) > 1 else '',
                                 total_shift_max_abs=float(np.max(np.abs(tot))),
                                 error_auto_mean=float(np.mean([v['error_auto'] for v in vals])),
                                 twice_cross_mean=float(np.mean([v['twice_cross'] for v in vals])),
                                 per_ell_auto_over_S_max=float(max(p['error_auto_over_S_pipe_max'] for p in per_ell)),
                                 per_ell_abs_shift_over_S_max=float(max(p['abs_shift_over_S_pipe_max'] for p in per_ell))))
        fg = res['fg_subtraction_toy']
        for key in ('pipeline_l2_200', 'gauss_l2_200', 'pipeline_l2_30', 'pipeline_l30_200'):
            rows.append(dict(case=case, group='(CMB00+FG)-FG toy', projection=key, n=1,
                             total_shift_mean=fg['projections'][key]['total_shift'], total_shift_std='',
                             total_shift_max_abs=abs(fg['projections'][key]['total_shift']),
                             error_auto_mean=fg['projections'][key]['error_auto'], twice_cross_mean='',
                             per_ell_auto_over_S_max=fg['per_ell_error_auto_over_S_pipe_max_l2_200'],
                             per_ell_abs_shift_over_S_max=''))
    return rows


def fig_spectra(case, res, c):
    ell = c['ell']
    sel = ell >= 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    ax = axes[0]
    ax.loglog(ell[sel], c['lens_obs_pipeline'][sel], 'k-', lw=1, label='lensing BB x T_l^2')
    ax.loglog(ell[sel], 1e-8 * c['tensor_obs_pipeline'][sel], 'k--', lw=1.5, label='r=1e-8 tensor x T_l^2')
    for s, col in (('cmb_seed00', 'tab:blue'), ('fg402_full', 'tab:red'), ('cmb00_plus_fg402', 'tab:purple')):
        ax.loglog(ell[sel], c[s + '__bb_f64'][sel], color=col, lw=1.6, label=s + ' Float64')
        ax.loglog(ell[sel], c[s + '__bb_f32'][sel], color=col, lw=0.8, ls=':', label=s + ' Float32')
    ax.set_xlabel('multipole l'); ax.set_ylabel('C_l^BB  [uK^2]')
    ax.set_title('Map BB, %s' % CASES[case], fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    ax.loglog(ell[sel], 1e-8 * c['tensor_obs_pipeline'][sel], 'k--', lw=1.5, label='r=1e-8 tensor x T_l^2')
    for k in range(10):
        ax.loglog(ell[sel], c['cmb_seed%02d__error_auto' % k][sel], color='tab:blue', lw=0.6, alpha=.6,
                  label='CMB seeds 00-09' if k == 0 else None)
    for s, col in (('fg402_full', 'tab:red'), ('fg402_I_only', 'tab:orange'), ('fg402_P_only', 'tab:green'),
                   ('cmb00_plus_fg402', 'tab:purple')):
        y = c[s + '__error_auto'][sel]
        ax.loglog(ell[sel], y, color=col, lw=1.2,
                  label=s + (' (identically 0, not drawn)' if not np.any(y) else ''))
    ax.loglog(ell[sel], np.abs(c['fg_subtraction__error_auto'][sel]), color='tab:cyan', lw=1.2,
              label='(CMB00+FG)-FG toy')
    ax.set_xlabel('multipole l'); ax.set_ylabel('C_l^BB of (M32 - M64)  [uK^2]')
    ax.set_title('Float32 error auto-spectrum', fontsize=10)
    ax.axvspan(200, ell[-1], color='0.9', zorder=-1)
    ax.legend(fontsize=7)
    p = FIG / ('cl_bb_%s.png' % case)
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


EDGES = np.array([2, 4, 6, 10, 15, 20, 30, 40, 60, 80, 100, 130, 160, 200, 257])


def binned(ell, y):
    """(2l+1)-weighted band average of a per-ell curve; returns band centres and values."""
    xc, yc = [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sl = (ell >= lo) & (ell < hi)
        w = 2 * ell[sl] + 1
        xc.append(np.sum(w * ell[sl]) / np.sum(w)); yc.append(np.sum(w * y[sl]) / np.sum(w))
    return np.array(xc), np.array(yc)


def fig_signed(case, res, c):
    ell = c['ell']
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    x, t = binned(ell, 1e-8 * c['tensor_obs_pipeline'])
    for ax in axes:
        ax.plot(x, t, 'k--', lw=1.2, label='+/- r=1e-8 tensor x T_l^2')
        ax.plot(x, -t, 'k--', lw=1.2)
        ax.axvspan(200, ell[-1], color='0.9', zorder=-1)
        ax.set_xscale('log'); ax.set_xlabel('multipole l (binned, 2l+1 weights)')
    ax = axes[0]
    for k in range(10):
        ax.plot(*binned(ell, c['cmb_seed%02d__shift' % k]), '-', color='tab:blue', lw=.7, alpha=.7,
                label='CMB seeds 00-09' if k == 0 else None)
    ax.plot(*binned(ell, c['tensor_r1_t1__shift']), '-', color='tab:green', lw=1, label='tensor r=1 t1')
    ax.plot(*binned(ell, c['fg_subtraction__shift']), 'o-', color='tab:cyan', ms=3, lw=1.2, label='(CMB00+FG)-FG toy')
    ax.set_yscale('symlog', linthresh=1e-15)
    ax.set_ylabel('binned C_l^BB(M32) - C_l^BB(M64) = 2C(B64,dB)+C(dB)  [uK^2]')
    ax.set_title('CMB-only, tensor and foreground-subtraction toy', fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    for s, col in (('fg402_full', 'tab:red'), ('cmb00_plus_fg402', 'tab:purple')):
        ax.plot(*binned(ell, c[s + '__shift']), 'o-', color=col, ms=3, lw=1.2, label=s + ' (raw map)')
        ax.plot(*binned(ell, c[s + '__error_auto']), ':', color=col, lw=1, label=s + ' auto C(dB) only')
    ax.set_yscale('symlog', linthresh=1e-13)
    ax.set_title('402 GHz foreground maps (numerical error size of the channel, not an r bias)', fontsize=9)
    ax.legend(fontsize=7)
    fig.suptitle('Signed Float32 - Float64 BB shift, %s' % CASES[case], fontsize=10)
    p = FIG / ('cl_bb_signed_%s.png' % case)
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig_transfer(case, res, c):
    ell = c['ell']
    sel = ell >= 2
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    ax.plot(ell[sel], c['transfer_BB'][sel] ** 2, label='pipeline T_l^2 (B-only tensor, Float64)')
    ax.plot(ell[sel], c['gauss_beam2'][sel], '--', label='circular Gaussian 50 arcmin B_l^2')
    ax.plot(ell[sel], np.abs(c['tensor_EB_leak'][sel]) / c['tensor_obs_pipeline'][sel], ':',
            label='|tensor E->B leak| / S_l')
    ax.set_yscale('log'); ax.set_xlabel('multipole l'); ax.set_ylabel('ratio')
    ax.set_title('Tensor B transfer, %s' % CASES[case], fontsize=10)
    ax.legend(fontsize=8)
    p = FIG / ('transfer_%s.png' % case)
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig_summary(data):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    labels = [g for g, _ in GROUPS[:7]] + ['(CMB00+FG)-FG toy']
    markers = dict(A_qpair_ideal='o', B_qpair_none='s', C_single_ideal='^', D_qpair2_ideal='D')
    width = .18
    handles = []
    for j, (case, (res, _)) in enumerate(data.items()):
        x0 = np.arange(len(labels)) + (j - 1.5) * width
        for i, (gname, skies) in enumerate(GROUPS[:7]):
            vals = np.array([res['skies'][s]['projections']['pipeline_l2_200']['total_shift'] for s in skies])
            auto = np.array([res['skies'][s]['projections']['pipeline_l2_200']['error_auto'] for s in skies])
            for v in vals:
                ax.plot(x0[i], abs(v), markers[case], ms=5, mfc='none' if v < 0 else None,
                        color='C%d' % j, alpha=.8)
            ax.plot(x0[i], auto.mean(), 'x', color='C%d' % j, ms=6)
            if not np.any(vals) and not np.any(auto):
                ax.text(x0[i], 3e-14, '0', color='C%d' % j, ha='center', fontsize=8)
        v = res['fg_subtraction_toy']['projections']['pipeline_l2_200']['total_shift']
        ax.plot(x0[-1], abs(v), markers[case], ms=5, mfc='none' if v < 0 else None, color='C%d' % j)
        ax.plot(x0[-1], res['fg_subtraction_toy']['projections']['pipeline_l2_200']['error_auto'], 'x', color='C%d' % j)
        handles.append(Line2D([], [], marker=markers[case], color='C%d' % j, ls='', label=CASES[case]))
    handles += [Line2D([], [], marker='o', color='k', ls='', label='|signed total|, filled: positive'),
                Line2D([], [], marker='o', color='k', mfc='none', ls='', label='|signed total|, open: negative'),
                Line2D([], [], marker='x', color='k', ls='', label='error auto C(dB) (mean over seeds)'),
                Line2D([], [], ls='', label="'0': exactly zero (I-only input, Q/U error identically 0)")]
    for val, lab, col in REFS:
        ax.axhline(val, color=col, ls='--', lw=1)
        ax.text(len(labels) - .45, val * 1.15, lab, fontsize=7, color=col)
    ax.set_yscale('log'); ax.set_ylim(1e-15, 3)
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, rotation=20, fontsize=8)
    ax.set_ylabel('|delta r| equivalent, l=2-200, pipeline template')
    ax.set_title('Float32 - Float64 BB as delta r: signed total 2C(B64,dB)+C(dB) and error auto C(dB)', fontsize=10)
    ax.legend(handles=handles, fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1.0))
    p = FIG / 'delta_r_summary.png'
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def fig_compare(data, a, b, title, name):
    if a not in data or b not in data:
        return None
    ca, cb = data[a][1], data[b][1]
    ell = ca['ell']
    sel = ell >= 2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, sk in zip(axes, (('fg402_I_only', 'fg402_P_only', 'fg402_full'), ('cmb00_I_only', 'cmb00_P_only', 'cmb_seed00'))):
        ax.loglog(ell[sel], 1e-8 * ca['tensor_obs_pipeline'][sel], 'k--', lw=1.2, label='r=1e-8 x T_l^2')
        for s, col in zip(sk, ('tab:orange', 'tab:green', 'tab:red')):
            for cc, nm, ls, lw in ((ca, a, '-', 1.3), (cb, b, ':', .9)):
                y = cc[s + '__error_auto'][sel]
                ax.loglog(ell[sel], y, color=col, lw=lw, ls=ls, label='%s: %s%s' % (
                    nm.split('_')[0], s, ' (identically 0, not drawn)' if not np.any(y) else ''))
        ax.set_xlabel('multipole l'); ax.set_ylabel('C_l^BB(M32 - M64)  [uK^2]')
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    p = FIG / name
    fig.savefig(p, dpi=130); plt.close(fig)
    return p


def main():
    OUT.mkdir(exist_ok=False); FIG.mkdir(exist_ok=False)
    data = load()
    rows = table(data)
    with open(OUT / 'delta_r_table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    figs = []
    for case, (res, c) in data.items():
        figs += [fig_spectra(case, res, c), fig_signed(case, res, c), fig_transfer(case, res, c), fig_gain(case, res)]
    figs.append(fig_summary(data))
    figs.append(fig_compare(data, 'A_qpair_ideal', 'C_single_ideal',
                            'Float32 error auto: qpair (solid) vs single detector (dotted), ideal HWP', 'pair_vs_single.png'))
    figs.append(fig_compare(data, 'A_qpair_ideal', 'B_qpair_none',
                            'Float32 error auto: qpair ideal HWP (solid) vs no HWP (dotted)', 'hwp_ideal_vs_none.png'))
    figs = [p for p in figs if p is not None]
    summary = dict(cases_available=list(data), cases_missing=[c for c in CASES if c not in data],
                   figures=[str(p) for p in figs], table=str(OUT / 'delta_r_table.csv'),
                   script_sha256=sha(Path(__file__)), units='C_ell uK^2; delta r dimensionless')
    for case, (res, _) in data.items():
        summary[case] = dict(
            cmb_total_shift_pipeline_l2_200=res['cmb_seed_statistics']['pipeline_l2_200']['total_shift'],
            cmb_error_auto_pipeline_l2_200=res['cmb_seed_statistics']['pipeline_l2_200']['error_auto'],
            fg=dict((s, res['skies'][s]['projections']['pipeline_l2_200']) for s in
                    ('fg402_full', 'fg402_I_only', 'fg402_P_only', 'cmb00_plus_fg402', 'cmb00_I_only', 'cmb00_P_only')),
            fg_subtraction_toy=res['fg_subtraction_toy']['projections']['pipeline_l2_200'],
            per_ell=dict((s, res['skies'][s]['per_ell_l2_200']) for s in ('cmb_seed00', 'fg402_full', 'fg402_P_only')),
            stokes_relative_rms=dict((s, res['skies'][s]['stokes_relative_rms']) for s in ('cmb_seed00', 'fg402_full', 'fg402_I_only')),
            component_split=res['checks']['component_split'], linearity=res['checks']['linearity_relative_l2'],
            calibration=res['checks']['calibration'], transfer=res['transfer'], audit=res['audit'])
        gd = res['gain_diagnostic']
        if gd is not None:
            summary[case]['gain_diagnostic'] = dict(
                g_map=dict((s, gd['skies'][s]['g_map']) for s in ('cmb_seed00', 'fg402_full', 'tensor_r1_t1')),
                QU_error_variance_fraction_removed_by_gain=dict(
                    (s, gd['skies'][s].get('QU_error_rms_fraction_removed_by_gain')) for s in ('cmb_seed00', 'fg402_full')),
                gain_removed_delta_r_pipeline_l2_200_diagnostic_only=dict(
                    (s, gd['gain_removed_delta_r_pipeline_l2_200'][s]) for s in
                    ('cmb_seed00', 'fg402_full', 'cmb00_plus_fg402', 'fg_subtraction_toy')))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(dict(available=summary['cases_available'], figures=len(figs))))


if __name__ == '__main__':
    main()
