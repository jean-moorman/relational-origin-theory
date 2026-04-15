"""
simulate_spectral.py — Agent 1: Spectral Dimension & Finite-Size Scaling
Relational Origin Theory Autoresearch v4

Three questions to answer:
  Q1: Does t_crossover stabilise as N grows? (physical scale vs finite-size artifact)
  Q2: Does η(D_G) develop a nonzero value at p_nl = 1/3? (CP symmetry breaking)
  Q3: Does d_s^E approach 4 at large N with p_nl = 1/3? (the main prediction)

TWO COMPUTATIONAL REGIMES:
  KREIN regime (N ≤ 6): full eigendecomposition of D_G (4N×4N).
    Outputs: t_crossover, d_s^K_UV, η, n+/n- balance.
    Constraint: N=6 → 4372×4372 matrix (manageable), N=7 → prohibitive.

  EUCLIDEAN regime (N ≥ 6): sparse Laplacian eigensolver (100 eigenvalues).
    Outputs: d_s^E_IR, d_s^E_UV, dimension_flow.
    Scales to N=9 (19683 vertices) within minutes.

THE p_nl = 1/3 CHOICE:
  With branching b=3 and 3 spatial directions, the theoretical estimate for
  Lorentzian completeness is: each temporal proliferation step should produce
  on average 1 non-local edge distributed across the 3 spatial axes.
  This gives p_nl = 1 (one non-local edge per step), or equivalently 1/3 per
  spatial axis. As a first-principles test, p_nl = 1/3 is used.
  [P-CAUSAL] This is a guess from scaling, not derived from the theory.

THE n₊ = n₋ SYMMETRY:
  For a symmetric proliferation tree (no non-local edges), the S₃ permutation
  symmetry of each node's 3 branches ensures n₊ = n₋ exactly.
  Non-local edges (p_nl > 0) break this symmetry → n₊ ≠ n₋ per realisation.
  η(D_G) = 0 at p_nl=0 is structural (not numerical); η ≠ 0 at p_nl > 0
  is a realisation-dependent quantity. Its distribution across realisations
  and its scaling with N are the physically relevant signals.

MEASUREMENT WINDOW for d_s^K:
  d_s^K is measured on [t_min, 0.5 × t_crossover] to avoid the divergence
  of d_s^K near the zero crossing of P_J(t). Points near t_crossover have
  log|P_J| → −∞ and distort the spectral dimension estimate.
"""

import numpy as np
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from prepare import (
    proliferate, build_spinorial_dirac, verify_j_structure,
    compute_krein_spectral_data, compute_euclidean_spectral_data,
    GAMMA, log_result, load_log,
)

# ============================================================
# PARAMETERS — agent edits these
# ============================================================

# Krein regime: full eigendecomposition (N ≤ 6 recommended)
N_KREIN         = []
N_TRIALS_KREIN  = 1

# Euclidean-only regime: sparse solver (N ≥ 6)
N_EUCLIDEAN     = [6, 7, 8, 9]
N_TRIALS_EUCL   = 6

BRANCHING       = 3
P_NL            = 1/3    # Theoretical estimate: 1 non-local edge per step / 3 axes
DIRECTED_CT     = False

TIME_BUDGET     = 90 * 60

T_VALUES   = np.logspace(-2, 2, 50)
T_IR_THRESH = 5.0
T_UV_THRESH = 0.1


# ============================================================
# HELPERS
# ============================================================

def _euclidean_summary(G: dict) -> dict:
    """Extract d_s^E_IR, d_s^E_UV, dimension_flow from Euclidean analysis."""
    esd = compute_euclidean_spectral_data(G, T_VALUES, n_eigs=min(120, G['n_vertices']-2))
    ir_mask = T_VALUES > T_IR_THRESH
    uv_mask = T_VALUES < T_UV_THRESH
    d_ir = float(np.median(esd['d_s_eucl'][ir_mask])) if ir_mask.any() else float(esd['d_s_eucl'][-1])
    d_uv = float(np.median(esd['d_s_eucl'][uv_mask])) if uv_mask.any() else float(esd['d_s_eucl'][0])
    return dict(
        d_s_E_IR=round(d_ir, 4),
        d_s_E_UV=round(d_uv, 4),
        dimension_flow=round(abs(d_ir - 4.0) + abs(d_uv - 2.0), 4),
    )


def _eta_and_balance(ksd: dict) -> dict:
    """Extract n+/n- balance and eta from Krein spectral data."""
    total = ksd['n_positive'] + ksd['n_negative'] + ksd['n_neutral']
    imbalance = ksd['n_positive'] - ksd['n_negative']
    frac_positive = ksd['n_positive'] / max(total, 1)
    return dict(
        n_positive=ksd['n_positive'],
        n_negative=ksd['n_negative'],
        n_neutral=ksd['n_neutral'],
        krein_imbalance=imbalance,       # n₊ - n₋ (nonzero = symmetry broken)
        krein_frac_positive=round(frac_positive, 4),
        eta_invariant=ksd['eta_invariant'],
    )


# ============================================================
# TRIAL FUNCTIONS
# ============================================================

def run_krein_trial(n_steps: int, trial: int) -> dict:
    """Full Krein + Euclidean analysis."""
    G = proliferate(n_steps, BRANCHING, P_NL, seed=trial * 137 + n_steps * 17)
    n = G['n_vertices']

    D, J_sa = build_spinorial_dirac(G, directed_ct=DIRECTED_CT)
    chk = verify_j_structure(D, J_sa)
    if not chk['pontryagin_confirmed']:
        return dict(error='J² ≠ −I', n_steps=n_steps, trial=trial, mode='krein')

    euc = _euclidean_summary(G)
    ksd = compute_krein_spectral_data(D, J_sa, T_VALUES)
    bal = _eta_and_balance(ksd)

    return dict(mode='krein', n_steps=n_steps, trial=trial, n_vertices=n,
                n_nonlocal=len(G['nonlocal_edges']),
                **euc,
                t_crossover=ksd['t_crossover'],
                d_s_K_UV=ksd['d_s_K_UV'],
                n_sign_changes=ksd['n_sign_changes'],
                frac_imaginary=round(ksd['frac_imaginary'], 4),
                **bal)


def run_euclidean_trial(n_steps: int, trial: int) -> dict:
    """Euclidean-only analysis (no full eigendecomposition)."""
    G = proliferate(n_steps, BRANCHING, P_NL, seed=trial * 137 + n_steps * 17)
    n = G['n_vertices']
    euc = _euclidean_summary(G)
    return dict(mode='euclidean', n_steps=n_steps, trial=trial, n_vertices=n,
                n_nonlocal=len(G['nonlocal_edges']), **euc)


# ============================================================
# MAIN
# ============================================================

def run_experiment():
    params = dict(BRANCHING=BRANCHING, P_NL=round(P_NL, 4),
                  N_KREIN=N_KREIN, N_EUCLIDEAN=N_EUCLIDEAN,
                  DIRECTED_CT=DIRECTED_CT)
    print(f"\n{'='*70}")
    print("  ROT Autoresearch v4 — Agent 1: Spectral Dimension (N-Scaling)")
    print(f"{'='*70}")
    for k, v in params.items():
        print(f"  {k:20s} = {v}")
    print(f"  {'p_nl':20s} = {P_NL:.4f}  [theoretical: 1/branching = {1/BRANCHING:.4f}]")

    prior = load_log()
    prior_flows = [r.get('dimension_flow', 99) for r in prior if 'dimension_flow' in r]
    if prior_flows:
        print(f"\n  Prior best dimension_flow: {min(prior_flows):.4f}")
    print(f"{'='*70}\n")

    t_start = time.time()
    all_results = []
    by_n_krein = {n: [] for n in N_KREIN}
    by_n_eucl  = {n: [] for n in N_EUCLIDEAN}

    # ---- Krein regime ----
    print("  KREIN REGIME (full eigendecomposition)")
    print(f"  {'N':>4}  {'n':>6}  {'flow':>7}  {'d_E_IR':>8}  {'t_cross':>9}  "
          f"{'d_K_UV':>8}  {'η':>7}  {'n₊-n₋':>7}  {'n₀':>5}")
    for n_steps in N_KREIN:
        for trial in range(N_TRIALS_KREIN):
            if time.time() - t_start > TIME_BUDGET:
                break
            r = run_krein_trial(n_steps, trial)
            if 'error' in r:
                print(f"  ⚠ N={n_steps} trial {trial}: {r['error']}")
                continue
            elapsed = time.time() - t_start
            tc = f"{r['t_crossover']:.3f}" if r['t_crossover'] else "None "
            print(f"  {n_steps:>4}  {r['n_vertices']:>6}  "
                  f"{r['dimension_flow']:>7.4f}  {r['d_s_E_IR']:>8.4f}  "
                  f"{tc:>9}  {r['d_s_K_UV']:>8.4f}  "
                  f"{r['eta_invariant']:>7.2f}  {r['krein_imbalance']:>7}  "
                  f"{r['n_neutral']:>5}  ({elapsed:.1f}s)")
            all_results.append(r)
            by_n_krein[n_steps].append(r)
            log_result(r, params)

    # ---- Euclidean regime ----
    print(f"\n  EUCLIDEAN REGIME (sparse solver, large N)")
    print(f"  {'N':>4}  {'n':>6}  {'flow':>7}  {'d_E_IR':>8}  {'d_E_UV':>8}")
    for n_steps in N_EUCLIDEAN:
        for trial in range(N_TRIALS_EUCL):
            if time.time() - t_start > TIME_BUDGET:
                break
            r = run_euclidean_trial(n_steps, trial)
            elapsed = time.time() - t_start
            print(f"  {n_steps:>4}  {r['n_vertices']:>6}  "
                  f"{r['dimension_flow']:>7.4f}  {r['d_s_E_IR']:>8.4f}  "
                  f"{r['d_s_E_UV']:>8.4f}  ({elapsed:.1f}s)")
            all_results.append(r)
            by_n_eucl[n_steps].append(r)
            log_result(r, params)

    # ---- Summary ----
    print(f"\n{'='*70}")
    print("  FINITE-SIZE SCALING SUMMARY")
    print(f"\n  Krein regime — t_crossover and η vs N:")
    print(f"  {'N':>4}  {'n_verts':>8}  {'d_E_IR':>8}  {'t_cross_mean':>13}  "
          f"{'t_cross_std':>12}  {'eta_mean':>10}  {'imbal_mean':>11}")
    for n_steps in N_KREIN:
        rs = [r for r in by_n_krein[n_steps] if 'error' not in r]
        if not rs:
            continue
        mean_n     = np.mean([r['n_vertices'] for r in rs])
        mean_ir    = np.mean([r['d_s_E_IR'] for r in rs])
        tcs = [r['t_crossover'] for r in rs if r['t_crossover'] is not None]
        tc_mean = np.mean(tcs) if tcs else float('nan')
        tc_std  = np.std(tcs)  if tcs else float('nan')
        eta_mean = np.mean([r['eta_invariant'] for r in rs])
        imb_mean = np.mean([r['krein_imbalance'] for r in rs])
        print(f"  {n_steps:>4}  {mean_n:>8.0f}  {mean_ir:>8.4f}  "
              f"{tc_mean:>13.4f}  {tc_std:>12.4f}  {eta_mean:>10.2f}  {imb_mean:>11.2f}")

    print(f"\n  Euclidean regime — d_s^E vs N (looking for approach to 4):")
    print(f"  {'N':>4}  {'n_verts':>8}  {'d_E_IR_mean':>12}  {'flow_mean':>11}")
    all_n_for_eucl = [r for r in all_results if 'dimension_flow' in r]
    for n_steps in N_EUCLIDEAN:
        rs = [r for r in by_n_eucl[n_steps] if 'error' not in r]
        if not rs:
            continue
        mean_n    = np.mean([r['n_vertices'] for r in rs])
        mean_ir   = np.mean([r['d_s_E_IR'] for r in rs])
        mean_flow = np.mean([r['dimension_flow'] for r in rs])
        print(f"  {n_steps:>4}  {mean_n:>8.0f}  {mean_ir:>12.4f}  {mean_flow:>11.4f}")

    print(f"\n  Q1 (t_crossover stable?): "
          f"need tc(N=5) ≈ tc(N=6) ≈ tc(N=7) for physical scale")
    print(f"  Q2 (η nonzero at p_nl=1/3?): "
          f"need |imbal_mean| > 0 and growing with N")
    print(f"  Q3 (d_s^E → 4?): "
          f"need d_E_IR to increase toward 4 as N grows")
    print(f"{'='*70}\n")

    return all_results


if __name__ == "__main__":
    run_experiment()
