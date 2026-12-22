"""Markdown tables for docs/science_pair_bb_20261210.md (at commit 814c3a9) from a report directory.
usage: doc_tables.py REPORT_TAG   (reads report_<TAG>/delta_r_table.csv and analysis/*/gain_diagnostic.json)
"""
from pathlib import Path
import csv, json, sys

ROOT = Path('/mnt/data_sda/ssd_8TB/program/private/nagano/scanvolver/remaining_work_20261210/pair_science')
CASES = ['A_qpair_ideal', 'B_qpair_none', 'C_single_ideal', 'D_qpair2_ideal']
HEAD = dict(A_qpair_ideal='A pair, HWP', B_qpair_none='B pair, no HWP', C_single_ideal='C single, HWP',
            D_qpair2_ideal='D two pairs, HWP')
GROUPS = ['CMB (10 seeds)', 'FG402 full', 'FG402 I-only', 'FG402 P-only', 'CMB00+FG402', 'CMB00 I-only',
          'CMB00 P-only', 'tensor r=1 t1', '(CMB00+FG)-FG toy']


def fmt(x):
    if x in ('', None):
        return '-'
    x = float(x)
    return '0' if x == 0 else '%.2g' % x if abs(x) >= 1e-2 else '%.1e' % x


def main():
    tag = sys.argv[1]
    rows = list(csv.DictReader(open(ROOT / ('report_' + tag) / 'delta_r_table.csv')))
    cases = [c for c in CASES if any(r['case'] == c for r in rows)]
    get = lambda c, g, p: next((r for r in rows if r['case'] == c and r['group'] == g and r['projection'] == p), None)
    out = []
    for proj, title in (('pipeline_l2_200', 'l = 2-200'), ('pipeline_l30_200', 'l = 30-200')):
        out.append('**%s, pipeline template.** Error auto C(dB) / signed total 2C(B64,dB)+C(dB); '
                   'CMB: mean of 10 seeds for auto, mean +/- sd and max |.| for the signed total.\n' % title)
        out.append('| Sky | ' + ' | '.join(HEAD[c] for c in cases) + ' |')
        out.append('|---|' + '---|' * len(cases))
        for g in GROUPS:
            cells = []
            for c in cases:
                r = get(c, g, proj)
                if r is None:
                    cells.append('-')
                elif g.startswith('CMB (10'):
                    cells.append('%s / %s +/- %s (max %s)' % (fmt(r['error_auto_mean']), fmt(r['total_shift_mean']),
                                                              fmt(r['total_shift_std']), fmt(r['total_shift_max_abs'])))
                else:
                    cells.append('%s / %s' % (fmt(r['error_auto_mean']), fmt(r['total_shift_mean'])))
            out.append('| %s | %s |' % (g, ' | '.join(cells)))
        out.append('')
    out.append('**Largest per-l ratio, l = 2-200** (independent of the weights): C_l(dB)/S_l, where S_l is the r=1 template, '
               'so 1e-8 corresponds to the r = 1e-8 line.\n')
    out.append('| Sky | ' + ' | '.join(HEAD[c] for c in cases) + ' |')
    out.append('|---|' + '---|' * len(cases))
    for g in GROUPS:
        out.append('| %s | %s |' % (g, ' | '.join(fmt((get(c, g, 'pipeline_l2_200') or {}).get('per_ell_auto_over_S_max'))
                                                     for c in cases)))
    out.append('')
    out.append('**Coherent part of the Float32 error** (map-space Q/U gain g, `gain_diagnostic.json`) and delta r after '
               'removing it (diagnostic only):\n')
    out.append('| Quantity | ' + ' | '.join(HEAD[c] for c in cases) + ' |')
    out.append('|---|' + '---|' * len(cases))
    gd = {c: json.loads((ROOT / 'analysis' / c / 'gain_diagnostic.json').read_text()) for c in cases}
    out.append('| g(Q/U), CMB seed 0 | ' + ' | '.join(fmt(gd[c]['skies']['cmb_seed00']['g_map_QU']) for c in cases) + ' |')
    out.append('| g(I), CMB seed 0 | ' + ' | '.join(fmt(gd[c]['skies']['cmb_seed00']['g_map']['I']) for c in cases) + ' |')
    out.append('| g(Q/U), FG402 full | ' + ' | '.join(fmt(gd[c]['skies']['fg402_full']['g_map_QU']) for c in cases) + ' |')
    out.append('| FG402 full signed delta r, gain removed | ' + ' | '.join(
        fmt(gd[c]['gain_removed_delta_r_pipeline_l2_200']['fg402_full']['total_shift']) for c in cases) + ' |')
    out.append('| toy signed delta r, gain removed | ' + ' | '.join(
        fmt(gd[c]['gain_removed_delta_r_pipeline_l2_200']['fg_subtraction_toy']['total_shift']) for c in cases) + ' |')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
