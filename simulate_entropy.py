"""
simulate_entropy.py — Agent 3: Entropy Area Law
Relational Origin Theory Autoresearch v4

Current session experiments (extended program_entropy.md):
  1. Priority-1: p_nl scan with mean alpha_A, R^2_area across expanded grid.
  2. Priority-2: effective-dimension scan: fit alpha_A using area proxies
                 (n_in*n_out)^{(d-1)/d} for d in {2,3,4,5}; pick best-R^2.
  3. Priority-3: MERA probe at n_steps in {2,3} for p_nl in {0.1, 1/3, 0.5}.
  4. Priority-4: split S_causal vs S_spatial edge contributions.
  5. Priority-5: causal-slice bipartitions (depth-k splits) vs random.

All outputs logged to experiment_log.jsonl.
"""

import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from prepare import (
    proliferate, build_spinorial_dirac, build_incidence_matrices,
    compute_boundary_entropy, GAMMA, log_result, load_log,
)

# ============================================================
# PARAMETERS
# ============================================================

BRANCHING       = 3
P_NL_SCAN       = [0.0, 0.05, 0.1, 0.2, 1/3, 0.5, 0.7, 1.0]
N_STEPS_SCAN    = 6
N_TRIALS_SCAN   = 5
N_CUTS          = 50
TIME_BUDGET     = 30 * 60

P_NL_MERA       = [0.1, 1/3, 0.5]
N_STEPS_MERA    = [2, 3]
N_TRIALS_MERA   = 3


# ============================================================
# AREA PROXIES FOR ASSUMED DIMENSIONS
# ============================================================

def _fit(x, y):
    c = np.polyfit(x, y, 1)
    ss_res = np.sum((y - np.polyval(c, x))**2)
    ss_tot = np.sum((y - y.mean())**2) + 1e-30
    return float(c[0]), float(1 - ss_res / ss_tot)


def entropy_multi_d(G: dict, n_cuts: int = 50,
                    rng: np.random.Generator | None = None,
                    d_values: tuple = (2, 3, 4, 5)) -> dict:
    """
    Compute entropy scaling assuming various effective dimensions d.
    Area proxy for dimension d:  (n_in * n_out)^{(d-1)/d}
    Returns alpha and R^2 for each d and volume law.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = G['n_vertices']
    C_t, C_x, C_y, C_z = build_incidence_matrices(G)
    A_full = (C_t + C_x + C_y + C_z).tocsr()
    C_spatial = (C_x + C_y + C_z).tocsr()
    C_caus = C_t.tocsr()

    entropies, s_caus, s_spat, vols, ios = [], [], [], [], []
    # use random split points
    split_idxs = rng.integers(n // 5, 4 * n // 5, size=n_cuts)
    for split in split_idxs:
        inside = np.arange(int(split))
        outside = np.arange(int(split), n)
        cross_all = A_full[np.ix_(inside, outside)]
        cross_sp = C_spatial[np.ix_(inside, outside)]
        cross_ct = C_caus[np.ix_(inside, outside)]
        entropies.append(max(cross_all.nnz + cross_all.T.nnz, 1))
        s_spat.append(max(cross_sp.nnz + cross_sp.T.nnz, 1))
        s_caus.append(max(cross_ct.nnz + cross_ct.T.nnz, 1))
        vols.append(max(len(inside), 1))
        ios.append(len(inside) * len(outside))

    log_S = np.log(entropies)
    log_S_spat = np.log(s_spat)
    log_S_caus = np.log(s_caus)
    log_V = np.log(vols)
    out = {}
    for d in d_values:
        exp_ = (d - 1) / d
        log_A = np.log([max(x**exp_, 1.0) for x in ios])
        alpha, r2 = _fit(log_A, log_S)
        out[f'alpha_A_d{d}'] = round(alpha, 4)
        out[f'r2_A_d{d}']    = round(r2, 4)
    alpha_V, r2_V = _fit(log_V, log_S)
    out['alpha_V'] = round(alpha_V, 4)
    out['r2_V']    = round(r2_V, 4)
    # Causal vs spatial contributions fit against d=4 area proxy
    log_A4 = np.log([max(x**(3/4), 1.0) for x in ios])
    a_c, r_c = _fit(log_A4, log_S_caus)
    a_s, r_s = _fit(log_A4, log_S_spat)
    out['alpha_A_causal'] = round(a_c, 4)
    out['r2_A_causal']    = round(r_c, 4)
    out['alpha_A_spatial'] = round(a_s, 4)
    out['r2_A_spatial']    = round(r_s, 4)
    # Ratio-based fractions
    out['mean_frac_spatial'] = round(float(np.mean(
        [s/max(e,1) for s,e in zip(s_spat, entropies)])), 4)
    return out


# ============================================================
# CAUSAL-SLICE BIPARTITIONS
# ============================================================

def entropy_causal_slice(G: dict, d_values: tuple = (2, 3, 4, 5)) -> dict:
    """
    Use causal slices: inside = {v : depth(v) <= k} for k = 1..max_depth-1.
    The physically correct bipartition for a causal graph.
    """
    n = G['n_vertices']
    depth = G['depth']
    max_d = max(depth.values())
    C_t, C_x, C_y, C_z = build_incidence_matrices(G)
    A_full = (C_t + C_x + C_y + C_z).tocsr()
    C_spatial = (C_x + C_y + C_z).tocsr()
    C_caus = C_t.tocsr()

    entropies, s_caus, s_spat, ios, vols = [], [], [], [], []
    for k in range(1, max_d):
        inside = np.array(sorted([v for v, dd in depth.items() if dd <= k]))
        outside = np.array(sorted([v for v, dd in depth.items() if dd > k]))
        if len(inside) < 2 or len(outside) < 2:
            continue
        cross = A_full[np.ix_(inside, outside)]
        cross_sp = C_spatial[np.ix_(inside, outside)]
        cross_ct = C_caus[np.ix_(inside, outside)]
        entropies.append(max(cross.nnz + cross.T.nnz, 1))
        s_spat.append(max(cross_sp.nnz + cross_sp.T.nnz, 1))
        s_caus.append(max(cross_ct.nnz + cross_ct.T.nnz, 1))
        ios.append(len(inside) * len(outside))
        vols.append(len(inside))

    if len(entropies) < 3:
        return dict(slice_skipped=True)

    log_S = np.log(entropies)
    log_V = np.log(vols)
    out = {'slice_skipped': False, 'n_slices': len(entropies)}
    for d in d_values:
        exp_ = (d - 1) / d
        log_A = np.log([max(x**exp_, 1.0) for x in ios])
        alpha, r2 = _fit(log_A, log_S)
        out[f'slice_alpha_A_d{d}'] = round(alpha, 4)
        out[f'slice_r2_A_d{d}']    = round(r2, 4)
    a_V, r_V = _fit(log_V, log_S)
    out['slice_alpha_V'] = round(a_V, 4)
    out['slice_r2_V']    = round(r_V, 4)
    log_A4 = np.log([max(x**(3/4), 1.0) for x in ios])
    a_c, r_c = _fit(log_A4, np.log(s_caus))
    a_s, r_s = _fit(log_A4, np.log(s_spat))
    out['slice_alpha_A_causal']  = round(a_c, 4)
    out['slice_r2_A_causal']     = round(r_c, 4)
    out['slice_alpha_A_spatial'] = round(a_s, 4)
    out['slice_r2_A_spatial']    = round(r_s, 4)
    return out


# ============================================================
# MERA STRUCTURE PROBE (small N)
# ============================================================

def probe_mera_small(G: dict, max_n: int = 60) -> dict:
    """Compute full ground state of D_G^2, measure S_vN vs S_edge."""
    n = G['n_vertices']
    if n > max_n:
        return dict(mera_skipped=True, reason=f'n={n} > {max_n}')
    D, _ = build_spinorial_dirac(G)
    D2 = (D @ D).real

    try:
        eigs_d2, vecs_d2 = np.linalg.eigh(D2)
    except Exception as e:
        return dict(mera_skipped=True, reason=str(e))
    gs_idx = int(np.argmin(np.abs(eigs_d2)))
    gs = vecs_d2[:, gs_idx]
    rho_full = np.outer(gs, gs.conj())

    C_t, C_x, C_y, C_z = build_incidence_matrices(G)
    A_full = C_t + C_x + C_y + C_z

    cut_sizes = np.unique(np.round(
        np.linspace(max(2, n // 8), min(n - 2, 7 * n // 8), 10)).astype(int))

    S_vN, S_edge, ios = [], [], []
    for cut in cut_sizes:
        inside = np.arange(int(cut))
        inside_spinor = np.concatenate([np.arange(4*v, 4*v+4) for v in inside])
        rho_A = rho_full[np.ix_(inside_spinor, inside_spinor)]
        tr = rho_A.trace().real
        if abs(tr) > 1e-10:
            rho_A = rho_A / tr
        evs = np.maximum(la.eigvalsh(rho_A.real), 0.0)
        evs = evs[evs > 1e-15]
        s_vn = float(-np.sum(evs * np.log(evs + 1e-30)))
        outside = np.arange(int(cut), n)
        cross = A_full[np.ix_(inside, outside)]
        s_e = max(cross.nnz + cross.T.nnz, 1)
        S_vN.append(s_vn)
        S_edge.append(s_e)
        ios.append(int(cut) * (n - int(cut)))

    if len(S_vN) < 3:
        return dict(mera_skipped=True, reason='insufficient points')
    log_SvN = np.log(np.maximum(S_vN, 1e-5))
    log_Se  = np.log(S_edge)
    # area law fit for d=4 (3/4 exponent), and d=3, d=2
    out = {'mera_skipped': False,
           'gs_eigenvalue': round(float(eigs_d2[gs_idx]), 6),
           'n_vertices': n}
    for d in (2, 3, 4):
        exp_ = (d - 1) / d
        log_A = np.log([max(x**exp_, 1.0) for x in ios])
        alpha, r2 = _fit(log_A, log_SvN)
        out[f'mera_alpha_A_vN_d{d}'] = round(alpha, 4)
        out[f'mera_r2_A_vN_d{d}']    = round(r2, 4)
    # Bond-dimension estimate: S_vN / S_edge
    ratios = log_SvN - log_Se
    out['bond_dim_estimate']   = round(float(np.exp(np.mean(ratios))), 4)
    out['bond_dim_std']        = round(float(np.std(np.exp(ratios))), 4)
    a_se, r_se = _fit(log_Se, log_SvN)
    out['S_vN_vs_S_edge_slope'] = round(a_se, 4)
    out['S_vN_vs_S_edge_r2']    = round(r_se, 4)
    return out


# ============================================================
# MAIN DRIVER
# ============================================================

def run_experiment():
    t_start = time.time()
    params_base = dict(BRANCHING=BRANCHING, N_CUTS=N_CUTS,
                       agent='entropy', version='v4-extended')
    print("=" * 74)
    print("  ROT v4 — Agent 3 Extended: Entropy Area Law")
    print("=" * 74)

    # ---------- Priority 1+2+4: p_nl scan with multi-d and causal/spatial ----------
    print(f"\n[Priority 1+2+4] P_NL SCAN: n_steps={N_STEPS_SCAN}, "
          f"{N_TRIALS_SCAN} trials per p_nl, {len(P_NL_SCAN)} p_nl values\n")
    header = f"  {'p_nl':>6} {'n':>5} {'α_A(d=4)':>9} {'R²(d=4)':>8} " \
             f"{'best_d':>7} {'α@best':>8} {'R²@best':>8} " \
             f"{'α_V':>8} {'α_spat':>7} {'α_caus':>7} {'frac_sp':>7}"
    print(header)
    scan_agg: dict[float, list[dict]] = {}
    for p_nl in P_NL_SCAN:
        for trial in range(N_TRIALS_SCAN):
            if time.time() - t_start > TIME_BUDGET * 0.65:
                break
            seed = trial * 97 + int(p_nl * 1000)
            G = proliferate(N_STEPS_SCAN, BRANCHING, p_nl, seed=seed)
            rng = np.random.default_rng(seed + 1)
            res = entropy_multi_d(G, n_cuts=N_CUTS, rng=rng)
            # pick best d by R^2
            d_list = [2, 3, 4, 5]
            r2s = {d: res[f'r2_A_d{d}'] for d in d_list}
            best_d = max(r2s, key=lambda d: r2s[d])
            row = dict(p_nl=round(p_nl, 4), trial=trial,
                       n_vertices=G['n_vertices'],
                       n_nonlocal=len(G['nonlocal_edges']),
                       best_d=best_d,
                       alpha_A=res['alpha_A_d4'],  # label for legacy
                       r2_area=res['r2_A_d4'],
                       **res)
            scan_agg.setdefault(p_nl, []).append(row)
            log_result(row, {**params_base, 'N_STEPS': N_STEPS_SCAN,
                             'phase': 'p_nl_scan', 'p_nl': round(p_nl, 4)})
        rs = scan_agg.get(p_nl, [])
        if rs:
            def m(k):
                return float(np.mean([r[k] for r in rs]))
            best_d_mean = int(round(m('best_d')))
            print(f"  {p_nl:>6.4f} {int(m('n_vertices')):>5d} "
                  f"{m('alpha_A_d4'):>9.4f} {m('r2_A_d4'):>8.4f} "
                  f"{best_d_mean:>7d} "
                  f"{m(f'alpha_A_d{best_d_mean}'):>8.4f} "
                  f"{m(f'r2_A_d{best_d_mean}'):>8.4f} "
                  f"{m('alpha_V'):>8.4f} "
                  f"{m('alpha_A_spatial'):>7.4f} "
                  f"{m('alpha_A_causal'):>7.4f} "
                  f"{m('mean_frac_spatial'):>7.4f}")

    # ---------- Priority 5: causal-slice bipartitions ----------
    elapsed = time.time() - t_start
    print(f"\n[Priority 5] CAUSAL-SLICE BIPARTITIONS ({elapsed:.1f}s elapsed)")
    print(f"  {'p_nl':>6} {'α_A(d=4)':>9} {'R²(d=4)':>8} {'best_d':>7} "
          f"{'α_V':>8} {'α_spat':>8} {'α_caus':>8} {'n_sl':>5}")
    slice_agg: dict[float, list[dict]] = {}
    for p_nl in P_NL_SCAN:
        for trial in range(N_TRIALS_SCAN):
            if time.time() - t_start > TIME_BUDGET * 0.78:
                break
            seed = trial * 97 + int(p_nl * 1000) + 7
            G = proliferate(N_STEPS_SCAN, BRANCHING, p_nl, seed=seed)
            res = entropy_causal_slice(G)
            if res.get('slice_skipped'):
                continue
            d_list = [2, 3, 4, 5]
            r2s = {d: res[f'slice_r2_A_d{d}'] for d in d_list}
            best_d = max(r2s, key=lambda d: r2s[d])
            row = dict(p_nl=round(p_nl, 4), trial=trial,
                       n_vertices=G['n_vertices'],
                       n_nonlocal=len(G['nonlocal_edges']),
                       best_d=best_d, **res)
            slice_agg.setdefault(p_nl, []).append(row)
            log_result(row, {**params_base, 'N_STEPS': N_STEPS_SCAN,
                             'phase': 'causal_slice', 'p_nl': round(p_nl, 4)})
        rs = slice_agg.get(p_nl, [])
        if rs:
            def m(k):
                return float(np.mean([r[k] for r in rs]))
            best_d_mean = int(round(m('best_d')))
            print(f"  {p_nl:>6.4f} "
                  f"{m('slice_alpha_A_d4'):>9.4f} {m('slice_r2_A_d4'):>8.4f} "
                  f"{best_d_mean:>7d} "
                  f"{m('slice_alpha_V'):>8.4f} "
                  f"{m('slice_alpha_A_spatial'):>8.4f} "
                  f"{m('slice_alpha_A_causal'):>8.4f} "
                  f"{int(m('n_slices')):>5d}")

    # ---------- Priority 3: MERA probe at small N ----------
    elapsed = time.time() - t_start
    print(f"\n[Priority 3] MERA PROBE ({elapsed:.1f}s elapsed)")
    print(f"  {'n_st':>4} {'p_nl':>6} {'n':>4} "
          f"{'α_vN(d=4)':>10} {'R²(d=4)':>8} {'α_vN(d=3)':>10} {'R²(d=3)':>8} "
          f"{'bond_d':>8} {'σ_d':>7} {'S_vN:S_e_sl':>12}")
    for n_st in N_STEPS_MERA:
        for p_nl in P_NL_MERA:
            for trial in range(N_TRIALS_MERA):
                if time.time() - t_start > TIME_BUDGET * 0.92:
                    break
                seed = trial * 41 + int(p_nl * 1000) + n_st
                G = proliferate(n_st, BRANCHING, p_nl, seed=seed)
                res = probe_mera_small(G, max_n=80)
                if res.get('mera_skipped'):
                    print(f"  {n_st:>4} {p_nl:>6.4f} skipped: {res.get('reason')}")
                    continue
                row = dict(n_steps=n_st, p_nl=round(p_nl, 4), trial=trial,
                           **res)
                log_result(row, {**params_base, 'phase': 'mera_probe',
                                 'n_steps': n_st, 'p_nl': round(p_nl, 4)})
                print(f"  {n_st:>4} {p_nl:>6.4f} {res['n_vertices']:>4} "
                      f"{res['mera_alpha_A_vN_d4']:>10.4f} "
                      f"{res['mera_r2_A_vN_d4']:>8.4f} "
                      f"{res['mera_alpha_A_vN_d3']:>10.4f} "
                      f"{res['mera_r2_A_vN_d3']:>8.4f} "
                      f"{res['bond_dim_estimate']:>8.4f} "
                      f"{res['bond_dim_std']:>7.4f} "
                      f"{res['S_vN_vs_S_edge_slope']:>12.4f}")

    elapsed = time.time() - t_start
    print("\n" + "=" * 74)
    print(f"  Done in {elapsed:.1f}s.  Results logged to experiment_log.jsonl.")
    print("=" * 74)


if __name__ == "__main__":
    run_experiment()
