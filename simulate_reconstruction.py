"""
simulate_reconstruction.py — Agent 2: Lorentzian Reconstruction Prerequisites
Relational Origin Theory Autoresearch v4

Agent 2 investigates Problem 2.5: proving that the commutative limit of
the spectral triple (A_G, K_G, D_G, J) reconstructs a Lorentzian spin
manifold with metric signature (−,+,+,+).

This file uses the v4 framework from prepare.py:
  - Chiral gamma matrices, mostly-minus η
  - J_selfadj = I_N ⊗ γ⁰ (anti-Hermitian, Lorentzian selfadjointness)
  - J_krein = I_N ⊗ iγ⁰ (Hermitian, Krein inner product)
  - Branching = 3 (three spatial axes)
  - p_nl = 1/3 (theoretical estimate)

See ROT_reference.md and math_prerequisites_2_5.md for full context.
"""

import numpy as np
import scipy.linalg as la
import scipy.sparse.csgraph as csg
import time
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from prepare import (
    proliferate, build_spinorial_dirac, verify_j_structure,
    build_incidence_matrices, GAMMA, log_result, load_log,
)

# ============================================================
# PARAMETERS
# ============================================================

N_STEPS         = 4     # Small graph for dense linear algebra
BRANCHING       = 3
P_NL            = 1/3
DIRECTED_CT     = False
SELF_LOOP_WEIGHT = 1.0
N_TRIALS        = 4
TIME_BUDGET     = 25 * 60

# Scan grid for the main experiment
N_GRID          = [3, 4, 5]
P_NL_GRID       = [0.0, 0.1, 1/3, 0.5]


# ============================================================
# PREREQUISITE PROBES
# ============================================================

def probe_definitizability(D: np.ndarray, J_selfadj: np.ndarray,
                            J_krein: np.ndarray,
                            c_values=None) -> dict:
    """
    Prerequisite P2: Is D_G² definitizable on K_G?

    Definition: T is definitizable if ∃ polynomial p such that
    [p(T)f, f]_K ≥ 0 for all f, where [·,·]_K uses J_krein.

    Test: p(D²) = D⁴ + c·D² for various c. Definitizable if
    min eigenvalue of J_krein @ p(D²) ≥ 0 for some c.

    If definitizable: spectral theorem applies (Langer 1982), functional
    calculus exists, spectral dimension calculation is well-grounded.

    Returns best c and whether definitizable.
    """
    if c_values is None:
        c_values = np.linspace(-20, 20, 81)

    D2 = D @ D
    D4 = D2 @ D2

    best_c, best_min_eig = None, -np.inf
    for c in c_values:
        pD2 = D4 + c * D2
        JpD2 = J_krein @ pD2
        # Hermitian part (J_krein Hermitian, p(D²) not necessarily Hermitian)
        H = (JpD2 + JpD2.conj().T) / 2
        eigs = np.linalg.eigvalsh(H)
        m = float(np.min(eigs))
        if m > best_min_eig:
            best_min_eig = m
            best_c = float(c)

    threshold = 1e-6 * (np.linalg.norm(D2) ** 2 + 1)
    is_definitizable = best_min_eig >= -threshold

    return dict(best_c=round(best_c, 3) if best_c else None,
                min_residual=round(best_min_eig, 6),
                is_definitizable=is_definitizable)


def probe_definitizability_degree3(D: np.ndarray, J_krein: np.ndarray,
                                    grid: int = 11, rng: float = 10.0) -> dict:
    """
    Higher-degree probe: p(D²) = D⁶ + a D⁴ + b D².
    If degree-2 probe fails but this passes, D_G² IS definitizable — higher
    polynomial is just needed.
    """
    D2 = D @ D; D4 = D2 @ D2; D6 = D4 @ D2
    best = -np.inf
    best_ab = None
    a_vals = np.linspace(-rng, rng, grid)
    b_vals = np.linspace(-rng, rng, grid)
    for a in a_vals:
        for b in b_vals:
            pD2 = D6 + a * D4 + b * D2
            JpD2 = J_krein @ pD2
            H = (JpD2 + JpD2.conj().T) / 2
            eigs = np.linalg.eigvalsh(H)
            m = float(np.min(eigs))
            if m > best:
                best = m; best_ab = (float(a), float(b))
    threshold = 1e-6 * (np.linalg.norm(D2) ** 2 + 1)
    return dict(min_residual_d3=round(best, 6),
                is_definitizable_d3=best >= -threshold,
                best_ab=[round(best_ab[0], 3), round(best_ab[1], 3)] if best_ab else None)


def probe_spectral_character(D: np.ndarray, J_krein: np.ndarray) -> dict:
    """
    Characterise obstructions to definitizability.
    Return: real/imaginary eigenvalue fractions, max imaginary part,
    sign distribution in the temporal vs spatial Krein sectors.
    This tells us WHY definitizability fails if it does.
    """
    eigs = np.linalg.eigvals(D)
    real_part = eigs.real; imag_part = eigs.imag
    n_total = len(eigs)
    mostly_real = np.abs(imag_part) < 1e-6 * (np.abs(eigs) + 1e-30)
    mostly_imag = np.abs(real_part) < 1e-6 * (np.abs(eigs) + 1e-30)
    complex_pair = ~(mostly_real | mostly_imag)
    return dict(
        frac_real=float(np.mean(mostly_real)),
        frac_imag=float(np.mean(mostly_imag)),
        frac_complex=float(np.mean(complex_pair)),
        max_abs_imag=round(float(np.max(np.abs(imag_part))), 4),
        max_abs_real=round(float(np.max(np.abs(real_part))), 4),
        spectral_radius=round(float(np.max(np.abs(eigs))), 4),
    )


def probe_connes_distance(D: np.ndarray, G: dict, n_pairs: int = 25,
                           rng=None) -> dict:
    """
    Prerequisite P5 (partial): Connes distance approximation.

    d_C(v, u) = sup{|f(v) − f(u)| : ||[D, π(f)]|| ≤ 1}

    Approximation: ||[D, π(e_v)]|| for each vertex gives commutator norms.
    If Connes distance ∝ graph geodesic distance → D encodes correct geometry.
    Correlation → 1 required for reconstruction.

    The Connes distance being proportional to graph geodesic is necessary
    (though not sufficient) for the spectral triple to reconstruct the graph
    metric — which is the first step toward reconstructing a manifold.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = G['n_vertices']
    n4 = 4 * n

    # Commutator norms ||[D, diag(e_v ⊗ 1_4)]||_op
    # Expensive: only do for a random sample of vertices
    n_sample = min(30, n)
    sampled_verts = rng.choice(n, size=n_sample, replace=False)
    comm_norms = {}
    for v in sampled_verts:
        f_diag = np.zeros(n4, dtype=complex)
        f_diag[4*v:4*v+4] = 1.0
        F = np.diag(f_diag)
        comm = D @ F - F @ D
        # Spectral norm approximation (use Frobenius as proxy — faster)
        comm_norms[int(v)] = float(np.linalg.norm(comm, 'fro'))

    # Geodesic distances
    C_t, C_x, C_y, C_z = build_incidence_matrices(G)
    A_full = (C_t + C_x + C_y + C_z).toarray()
    geo = csg.shortest_path(A_full, directed=False)

    # Sample vertex pairs from sampled_verts
    geo_dists, connes_approx = [], []
    vertices = list(comm_norms.keys())
    for _ in range(n_pairs):
        i, j = rng.choice(len(vertices), size=2, replace=False)
        v, u = vertices[i], vertices[j]
        d_geo = geo[v, u]
        if np.isinf(d_geo) or d_geo == 0:
            continue
        cn_vu = max(comm_norms[v], comm_norms[u], 1e-8)
        geo_dists.append(float(d_geo))
        connes_approx.append(float(abs(v - u) / cn_vu))

    if len(geo_dists) < 3:
        return dict(connes_geo_corr=float('nan'), n_valid_pairs=0)

    corr = float(np.corrcoef(geo_dists, connes_approx)[0, 1])
    return dict(connes_geo_corr=round(corr, 4),
                n_valid_pairs=len(geo_dists),
                mean_comm_norm=round(float(np.mean(list(comm_norms.values()))), 4))


def probe_first_order_condition(D: np.ndarray, G: dict, n_sample: int = 8) -> dict:
    """
    Lorentzian axiom check: first-order condition [[D, a], b°] = 0.

    In Connes' framework, this requires the Dirac operator to be a first-order
    differential operator (no second derivatives). Verified for a sample of
    local observables a, b (diagonal operators on vertex subsets).

    If this fails → D_G is not a first-order differential operator →
    the reconstructed algebra is not C^∞(M) but something larger.
    """
    n = G['n_vertices']
    n4 = 4 * n
    rng = np.random.default_rng(42)

    residuals = []
    for _ in range(n_sample):
        # a = diagonal operator on random vertex subset
        mask_a = rng.random(n) < 0.3
        a_diag = np.repeat(mask_a.astype(complex), 4)
        A_op = np.diag(a_diag)
        # b° = same but for opposite (b in opposite algebra)
        mask_b = rng.random(n) < 0.3
        b_diag = np.repeat(mask_b.astype(complex), 4)
        B_op = np.diag(b_diag)

        comm_DA = D @ A_op - A_op @ D
        double_comm = comm_DA @ B_op - B_op @ comm_DA
        res = float(np.linalg.norm(double_comm, 'fro') /
                    (np.linalg.norm(D) * np.linalg.norm(A_op) * np.linalg.norm(B_op) + 1e-12))
        residuals.append(res)

    mean_res = float(np.mean(residuals))
    return dict(first_order_residual=round(mean_res, 6),
                first_order_satisfied=mean_res < 0.1)


def probe_eta_detailed(D: np.ndarray, J_krein: np.ndarray) -> dict:
    """
    Eta invariant analysis using J_krein (correct inner product).

    η(D_G) = Σ_{Re(λ)>0} ε(λ) − Σ_{Re(λ)<0} ε(λ)

    Physical interpretation: η ≠ 0 required for CP violation.
    At p_nl=0, tree symmetry forces η=0 exactly (not physical).
    At p_nl=1/3, η should be nonzero (stochastic from NCA assignment).
    The distribution of η across realisations and its N-scaling are the signal.

    Also returns the spectral asymmetry function η(s) (analytic continuation).
    """
    eigs, vecs = np.linalg.eig(D)
    Je = J_krein @ vecs
    ε = np.sign(np.einsum('ij,ij->j', vecs.conj(), Je).real)

    real_mask = np.abs(eigs.imag) < 1e-6 * (np.abs(eigs) + 1e-30)
    nonzero = np.abs(eigs) > 1e-8

    eta_s0 = float(np.sum(ε[real_mask] * np.sign(eigs[real_mask].real + 1e-30)))
    eta_total = float(np.sum(ε[nonzero] * np.sign(eigs[nonzero].real + 1e-30)))

    return dict(eta_s0=round(eta_s0, 4),
                eta_total=round(eta_total, 4),
                n_positive=int(np.sum(ε > 0)),
                n_negative=int(np.sum(ε < 0)),
                n_neutral=int(np.sum(ε == 0)),
                krein_imbalance=int(np.sum(ε > 0) - np.sum(ε < 0)))


# ============================================================
# MAIN
# ============================================================

def run_trial(trial: int, n_steps: int = None, p_nl: float = None,
              directed_ct: bool = None, run_deg3: bool = True) -> dict:
    n_steps = N_STEPS if n_steps is None else n_steps
    p_nl = P_NL if p_nl is None else p_nl
    directed_ct = DIRECTED_CT if directed_ct is None else directed_ct

    seed = trial * 97 + 3 + int(round(p_nl * 1000)) * 13 + n_steps * 7
    rng = np.random.default_rng(seed)
    G = proliferate(n_steps, BRANCHING, p_nl, seed=seed)
    n = G['n_vertices']

    D, J_sa = build_spinorial_dirac(G, SELF_LOOP_WEIGHT, directed_ct)
    J_krein = np.kron(np.eye(n), 1j * GAMMA[0])

    chk = verify_j_structure(D, J_sa)

    defn = probe_definitizability(D, J_sa, J_krein)
    # Degree-3 fallback: only if degree-2 failed (expensive)
    if run_deg3 and not defn['is_definitizable']:
        defn3 = probe_definitizability_degree3(D, J_krein, grid=9, rng=15.0)
    else:
        defn3 = dict(min_residual_d3=None, is_definitizable_d3=None, best_ab=None)
    spec = probe_spectral_character(D, J_krein)
    connes = probe_connes_distance(D, G, n_pairs=20, rng=rng)
    fo = probe_first_order_condition(D, G)
    eta = probe_eta_detailed(D, J_krein)

    return dict(trial=trial, n_vertices=n, n_steps_trial=n_steps,
                p_nl_trial=round(float(p_nl), 4), directed_ct=directed_ct,
                n_nonlocal=len(G['nonlocal_edges']),
                j_selfadj_ok=chk.get('pontryagin_confirmed', chk.get('all_passed', False)),
                **defn, **defn3, **spec, **connes, **fo, **eta)


def run_scan(n_grid=None, p_grid=None, directed_ct=False,
             n_trials=None, time_budget=None):
    n_grid = N_GRID if n_grid is None else n_grid
    p_grid = P_NL_GRID if p_grid is None else p_grid
    n_trials = N_TRIALS if n_trials is None else n_trials
    time_budget = TIME_BUDGET if time_budget is None else time_budget

    print(f"\n{'='*80}")
    print(f"  ROT v4 — Agent 2: Reconstruction Scan  DIRECTED_CT={directed_ct}")
    print(f"  N_grid={n_grid}  p_nl_grid={[round(p,3) for p in p_grid]}  trials={n_trials}")
    print(f"{'='*80}")
    print(f"  {'N':>2} {'p_nl':>5} {'tr':>3} {'n':>4} {'d2':>3} {'d3':>3} {'c*':>6} "
          f"{'a,b':>12} {'%imag':>6} {'corr':>6} {'1st':>6} {'η':>6} {'n₊-n₋':>6}")

    t_start = time.time()
    all_results = []

    for n_steps in n_grid:
        for p_nl in p_grid:
            for trial in range(n_trials):
                if time.time() - t_start > time_budget:
                    print("  [TIME BUDGET EXHAUSTED]")
                    return all_results
                try:
                    r = run_trial(trial, n_steps=n_steps, p_nl=p_nl,
                                  directed_ct=directed_ct)
                except Exception as e:
                    print(f"  !! error N={n_steps} p={p_nl:.3f} tr={trial}: {e}")
                    continue
                d2 = '✓' if r['is_definitizable'] else '✗'
                d3_raw = r.get('is_definitizable_d3')
                d3 = '✓' if d3_raw is True else ('—' if d3_raw is None else '✗')
                ab = r.get('best_ab')
                ab_str = f"{ab[0]:+.1f},{ab[1]:+.1f}" if ab else "    —    "
                print(f"  {n_steps:>2} {p_nl:>5.3f} {trial:>3} {r['n_vertices']:>4} "
                      f"{d2:>3} {d3:>3} {r.get('best_c',0):>6.2f} {ab_str:>12} "
                      f"{r.get('frac_imag',0)*100:>5.1f}% "
                      f"{r.get('connes_geo_corr',float('nan')):>6.3f} "
                      f"{r.get('first_order_residual',0):>6.3f} "
                      f"{r.get('eta_s0',0):>6.2f} "
                      f"{r.get('krein_imbalance',0):>6}")
                params = dict(N_STEPS=n_steps, BRANCHING=BRANCHING,
                              P_NL=round(float(p_nl), 4),
                              DIRECTED_CT=directed_ct,
                              SCAN=True)
                log_result(r, params)
                all_results.append(r)

    print(f"\n  Total elapsed: {time.time()-t_start:.1f}s  results: {len(all_results)}")
    return all_results


def run_experiment():
    # Priority 1: main scan, symmetric C_t
    results_sym = run_scan(directed_ct=False)

    elapsed = time.time  # no-op
    # Priority 4: directed C_t at the interesting point only
    print(f"\n{'='*80}")
    print("  Priority 4 — Directed C_t at N=4 p_nl=1/3 (Wick rotation test)")
    print(f"{'='*80}")
    results_dir = run_scan(n_grid=[4], p_grid=[1/3], directed_ct=True,
                           n_trials=4, time_budget=10*60)
    return results_sym + results_dir


if __name__ == "__main__":
    run_experiment()
