"""Print Markdown tables from analyse_random_pointing_pair.py comparison.json files."""
import json
import sys
from pathlib import Path

MODES = ("pair_TP", "pair_T", "pair_P", "single_A_T", "common_P")
NAMES = dict(pair_TP="独立ペアD (T+P, ρ=0)", pair_T="独立ペアD のT部分 (I→P)", pair_P="独立ペアD のP部分",
             single_A_T="単一検出器A T-only", common_P="共通ペア (ρ=1, P-only)")


def f(x, p=4):
    return "—" if x is None else f"{x:.{p}f}"


def ms(d, p=4):
    return f"{d['mean']:.{p}f} ± {d['se']:.{p}f}" if d.get("se") is not None else f"{d['mean']:.{p}f}"


for path in sys.argv[1:]:
    r = json.loads(Path(path).read_text())
    fq = r.get("foreground_frequency_ghz")
    print(f"\n### {'CMB' if fq is None else f'CMB+d1+s1 {fq:g} GHz'}  ({path})")
    print(f"seed pairs (A,B): {r['seed_pairs_AB']}; SBM draws {r['sbm_draws']}; MC draws {r['mc_draws']}; checks {json.dumps(r['checks']['A_reproduces_prior_rhs_relative'])}")
    print("\n| 信号 | Fit | SBM白色 BB | 直接(実位置)白色 BB | 直接/SBM | N_eff | 銀河面分散割合 | 3x3/2x2 (exact) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for m in MODES:
        for d in ("2", "3"):
            e = r["modes"][f"{m}_{d}"]["expectation"]
            rr = r["modes"][f"{m}_3"].get("bb_3x3_over_2x2_actual") if d == "3" else None
            print(f"| {NAMES[m]} | {d}x{d} | {e['sbm_white_ee_bb']:.4e} | {e['direct_actual_position_white_ee_bb']:.4e} | {e['direct_over_sbm']:.5f} | {e['n_eff_pixel_components']:.4g} | {e['galactic_plane_variance_share']:.4f} | {ms(rr) if rr else '—'} |")
    for spin in ("BB", "EE"):
        print(f"\n{spin}: exact/直接期待値 (mean ± SE)、SBM抽出/SBM共分散、exact/SBM抽出、同一乱数 exact/中心有限、exact/中心線形")
        print("\n| 信号 | Fit | 帯域 | exact/直接 | SBM抽出/共分散 | exact/SBM抽出 | exact/中心有限(対) | exact/中心線形(対) | MC 4平均 95%区間 | p |")
        print("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
        for m in MODES:
            for d in ("2", "3"):
                for b in ("2-30", "2-200", "201-600", "601-1200", "2-1200"):
                    it = r["modes"][f"{m}_{d}"]["bands"][b][spin]
                    mc = it.get("mc_calibration")
                    mcs = f"[{mc['mean_of_n_percentiles_2p5_16_50_84_97p5'][0]:.3f}, {mc['mean_of_n_percentiles_2p5_16_50_84_97p5'][4]:.3f}]" if mc else "—"
                    cf = ms(it["paired_actual_over_center_finite"]) if "paired_actual_over_center_finite" in it else "—"
                    print(f"| {NAMES[m]} | {d}x{d} | {b} | {ms(it['actual_over_direct'])} | {ms(it['sbm_draws_over_sbm_covariance'])} | "
                          f"{it['actual_over_sbm_draws']['ratio']:.4f} ± {it['actual_over_sbm_draws']['se']:.4f} | {cf} | "
                          f"{ms(it['paired_actual_over_linear_center'])} | {mcs} | {f(mc['two_sided_p'],3) if mc else '—'} |")
    print("\n偶数次 (seed0 antithetic): even/exact, odd/中心線形")
    print("\n| 信号 | Fit | 帯域 | EE even/exact | BB even/exact | EE odd/linear | BB odd/linear |")
    print("|---|---|---|---:|---:|---:|---:|")
    for m in MODES:
        for d in ("2", "3"):
            for b in ("2-200", "201-600", "2-1200"):
                it = r["modes"][f"{m}_{d}"]["bands"][b]
                if "seed0_even_over_actual" in it["BB"]:
                    print(f"| {NAMES[m]} | {d}x{d} | {b} | {it['EE']['seed0_even_over_actual']:.3e} | {it['BB']['seed0_even_over_actual']:.3e} | {it['EE']['seed0_odd_over_linear']:.4f} | {it['BB']['seed0_odd_over_linear']:.4f} |")
    print("\n領域 (seed0 と全seed)")
    print("\n| 信号 | Fit | 領域 | 全seed exact²/SBM分散 | 直接/SBM | exact分散割合 | SBM分散割合 | seed0 exact vs 中心有限 corr / relRMS | exact vs 中心線形 corr / relRMS |")
    print("|---|---|---|---:|---:|---:|---:|---|---|")
    for m in MODES:
        for d in ("2", "3"):
            for reg in ("all", "galactic_plane", "high_latitude"):
                x = r["modes"][f"{m}_{d}"]["maps"][reg]
                cf = x.get("seed0_actual_vs_center_finite"); ln = x.get("seed0_actual_vs_linear_center")
                cfs = f"{cf['correlation']:.4f} / {cf['relative_rms']:.4f}" if cf else "—"
                print(f"| {NAMES[m]} | {d}x{d} | {reg} | {x['actual_mean_square_over_sbm_variance_all_seeds']:.4f} | {f(x.get('direct_over_sbm'),5)} | {x['actual_variance_share_all_seeds']:.4f} | {x['sbm_variance_share']:.4f} | {cfs} | {ln['correlation']:.4f} / {ln['relative_rms']:.4f} |")
    print("\nモード間比")
    for d, s in r["summary"].items():
        print(f"- {d}x{d}: " + json.dumps(s))
