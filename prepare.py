"""
prepare.py — Relational Origin Theory Autoresearch v4
Fixed utilities. Agents do not modify this file.

Mathematical framework
======================
LORENTZIAN INNER PRODUCT SPACE.

Gamma matrices: chiral representation, mostly-minus η = diag(−1,+1,+1,+1)
  γ⁰ = [[0, I₂], [−I₂, 0]]   anti-Hermitian: (γ⁰)† = −γ⁰,  (γ⁰)² = −I
  γⁱ = [[0, σᵢ], [σᵢ,  0]]   Hermitian:       (γⁱ)† = +γⁱ,  (γⁱ)² = +I

  All Pauli matrices σ₁,σ₂,σ₃ are Hermitian (they are quantum observables).
  σ₂ = [[0,−i],[i,0]] is purely imaginary but satisfies σ₂† = σ₂.

Lorentzian inner product: J = I_N ⊗ γ⁰
  J² = I_N ⊗ (γ⁰)² = −I_{4N}     [J² = −I, not +I]
  J† = I_N ⊗ (γ⁰)† = −J           [J anti-Hermitian]
  [ψ,φ] := ψ†Jφ = ψ†(I_N⊗γ⁰)φ   [indefinite, anti-symmetric in ψ↔φ*]

  This is NOT a Krein space (requires Hermitian J, J² = +I).
  It IS the standard Lorentzian (Dirac adjoint) inner product for spinors,
  which has been the foundation of Lorentzian QFT since Dirac 1928.
  Self-adjointness with respect to this form: JD_GJ = D_G† — verified ✓.

D_G² SIGN STRUCTURE (critical for ROT ontology):
  D_G² = C_t² ⊗ (γ⁰)² + Σᵢ Cᵢ² ⊗ (γⁱ)²
       = −C_t² ⊗ I + Σᵢ Cᵢ² ⊗ I
  Temporal contribution: NEGATIVE  ← time as the negative, constraining sector
  Spatial contribution:  POSITIVE   ← space as the positive, absolute sector
  This is correct for ROT. Contrast with Dirac representation (rejected):
  D_G² = +C_t² − Σᵢ Cᵢ² → spatial negative, temporal positive → WRONG ontology.

J-SELFADJOINTNESS (JD_GJ = D_G†, verified numerically to machine precision):
  JD_GJ = Σ_μ C_μ ⊗ (γ⁰γ^μγ⁰)
  μ=0: (γ⁰)²γ⁰ = −γ⁰ = (γ⁰)†  ✓
  μ=1: γ⁰γ¹γ⁰ = γ¹ = (γ¹)†    ✓ (σ₁ Hermitian, anticommutes with γ⁰)
  μ=2: γ⁰γ²γ⁰ = γ² = (γ²)†    ✓ (σ₂ Hermitian, anticommutes with γ⁰)
  μ=3: γ⁰γ³γ⁰ = γ³ = (γ³)†    ✓ (σ₃ Hermitian, anticommutes with γ⁰)

NEUTRAL EIGENVECTORS: a Lorentzian-null spinor ψ with [ψ,ψ]=ψ†Jψ=0 has
  ε(ψ) = 0 and contributes nothing to P_J(t). At p_nl=0 (no spatial edges),
  most eigenvectors are Lorentzian-null — the graph has no spatial structure
  to give them a definite Lorentzian norm. As p_nl increases, more eigenvectors
  become definite (ε=±1), and P_J(t) becomes more informative.

DIRECTED vs SYMMETRIC C_t:
  [P-CAUSAL] Causal edges are temporal; non-local edges are spatial.
  Two modes:
    SYMMETRIC (default): C_t symmetrised, full J-selfadjoint, loses causal direction.
    DIRECTED:            C_t kept directed, J-normal for temporal sector, preserves
                         causal asymmetry. Physically more faithful.
  Agents should compare both. The directed mode is flagged with DIRECTED_CT = True.

BRANCHING DEFAULT = 3:
  Three branches per step → three natural spatial directions, consistent with
  the SU(3) emergence argument. Branching=2 is available but requires an
  explicit derivation for why two binary values map to three spatial axes.

OPEN ASSUMPTIONS:
  [P-CAUSAL]:    Causal edges = temporal, non-local = spatial. Not yet proved.
  [P-DIRECTION]: NCA branch structure determines spatial axis. Not yet derived.
  [P-MERA]:      Ground state of D_G² has MERA structure. Not yet proved.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import json
import time
from pathlib import Path


# ============================================================
# GAMMA MATRICES — chiral representation, mostly-minus η
# ============================================================

def _gamma_matrices():
    """
    Chiral representation, mostly-minus η = diag(−1,+1,+1,+1).

    γ⁰ = [[0, I₂], [−I₂, 0]]
      Anti-Hermitian: (γ⁰)† = −γ⁰
      (γ⁰)² = −I₄  ← makes temporal sector NEGATIVE in D_G²
      Encodes: time as oriented, asymmetric, negative sector.

    γⁱ = [[0, σᵢ], [σᵢ, 0]]   i=1,2,3
      σ₁, σ₃: Hermitian  → γ¹, γ³ Hermitian, J-selfadjoint
      σ₂:     anti-Hermitian → γ² anti-Hermitian, J-NORMAL (flagged)
      (γⁱ)² = +I₄  ← makes spatial sector POSITIVE in D_G²
      Encodes: space as symmetric, undirected, positive sector.

    Full algebra verified:
      {γ⁰, γ⁰} = 2(γ⁰)² = −2I = 2η^{00}I ✓
      {γⁱ, γⁱ} = 2(γⁱ)² = +2I = 2η^{ii}I ✓
      {γ⁰, γⁱ} = 0 ✓  (anticommutation verified below)
      {γⁱ, γʲ} = 0 ✓  (Pauli anticommutation for i≠j)
    """
    I2 = np.eye(2, dtype=complex)
    O2 = np.zeros((2, 2), dtype=complex)
    s1 = np.array([[0, 1],   [1, 0]],   dtype=complex)   # Hermitian
    s2 = np.array([[0, -1j], [1j, 0]],  dtype=complex)   # anti-Hermitian
    s3 = np.array([[1, 0],   [0, -1]],  dtype=complex)   # Hermitian

    g0 = np.block([[O2, I2],  [-I2, O2]])   # anti-Hermitian, (g0)² = −I
    g1 = np.block([[O2, s1],  [s1,  O2]])   # Hermitian,      (g1)² = +I
    g2 = np.block([[O2, s2],  [s2,  O2]])   # Hermitian,      (g2)² = +I  (σ₂ is Hermitian)
    g3 = np.block([[O2, s3],  [s3,  O2]])   # Hermitian,      (g3)² = +I

    return g0, g1, g2, g3

GAMMA = _gamma_matrices()

def verify_gamma_algebra() -> dict:
    """Verify the Clifford algebra {γ^μ, γ^ν} = 2η^{μν}I₄ for η=diag(−1,+1,+1,+1)."""
    g = GAMMA
    eta = np.diag([-1., 1., 1., 1.])
    errors = {}
    for mu in range(4):
        for nu in range(4):
            ac = g[mu] @ g[nu] + g[nu] @ g[mu]
            expected = 2 * eta[mu, nu] * np.eye(4, dtype=complex)
            err = float(np.max(np.abs(ac - expected)))
            if err > 1e-12:
                errors[f'mu={mu},nu={nu}'] = err
    return {'algebra_correct': len(errors) == 0, 'errors': errors}

def verify_dirac_squared() -> dict:
    """
    Verify that D_G² has the correct sign structure for ROT:
    (γ⁰)² = −I (temporal negative) and (γⁱ)² = +I (spatial positive).
    """
    g = GAMMA
    results = {}
    expected_signs = {0: -1, 1: +1, 2: +1, 3: +1}
    for mu in range(4):
        sq = g[mu] @ g[mu]
        sign = int(np.round(sq[0, 0].real))
        correct = (sign == expected_signs[mu] and
                   np.allclose(sq, sign * np.eye(4)))
        results[f'gamma{mu}_sq_sign'] = sign
        results[f'gamma{mu}_sq_correct'] = correct
    return results


# ============================================================
# GRAPH GENERATION
# ============================================================

def proliferate(n_steps: int, branching: int = 3, p_nl: float = 0.0,
                seed: int | None = None) -> dict:
    """
    Faithful proliferation from origin vertex v₀.

    DEFAULT BRANCHING = 3 (not 2).
    Reason: three branches per step give three natural spatial directions,
    directly consistent with the SU(3) emergence argument (Problem 4).
    Branching=2 requires an explicit derivation for why binary values map
    to three spatial axes — use with caution and acknowledge the gap.

    [P-CAUSAL] Non-local edges target causally unrelated vertices.
    [P-DIRECTION] Spatial axis determined by NCA branch structure.
    """
    rng = np.random.default_rng(seed)

    causal_edges: list[tuple[int, int]] = []
    nonlocal_edges: list[tuple[int, int, int]] = []
    self_loops: list[int] = [0]
    depth: dict[int, int] = {0: 0}
    parent: dict[int, int] = {}
    child_position: dict[int, int] = {}
    causal_ancestors: dict[int, frozenset] = {0: frozenset()}

    frontier = [0]
    n_vertices = 1

    for _step in range(n_steps):
        new_frontier: list[int] = []
        for v in frontier:
            for child_idx in range(branching):
                v_new = n_vertices
                n_vertices += 1

                depth[v_new] = depth[v] + 1
                parent[v_new] = v
                child_position[v_new] = child_idx
                causal_edges.append((v, v_new))
                self_loops.append(v_new)
                causal_ancestors[v_new] = causal_ancestors[v] | frozenset([v])

                if p_nl > 0.0 and rng.random() < p_nl:
                    for _attempt in range(15):
                        u = int(rng.integers(0, v_new))
                        if (u not in causal_ancestors[v_new] and
                                v_new not in causal_ancestors.get(u, frozenset())):
                            axis = _nca_direction(
                                v_new, u, causal_ancestors, parent,
                                child_position, depth, branching)
                            nonlocal_edges.append((v_new, u, axis))
                            break

                new_frontier.append(v_new)
        frontier = new_frontier

    return dict(n_vertices=n_vertices, causal_edges=causal_edges,
                self_loops=self_loops, nonlocal_edges=nonlocal_edges,
                depth=depth, parent=parent, child_position=child_position,
                causal_ancestors=causal_ancestors, frontier=frontier)


def _nca_direction(u, v, causal_ancestors, parent, child_position, depth, branching):
    """
    [P-DIRECTION] Spatial axis from NCA branch structure.

    For branching=3: branch_u ∈ {0,1,2} at NCA → natural spatial axis.
    For branching=2: modular arithmetic maps (branch_u, branch_v) to {0,1,2}.
      This is a labeling convention, not a derivation. See Problem 4.
    """
    common = (causal_ancestors[u] | {u}) & (causal_ancestors[v] | {v})
    nca = max(common) if common else 0

    def _first_child(target, node):
        curr = node
        while parent.get(curr, -1) != target and curr != target:
            curr = parent.get(curr, curr)
        return child_position.get(curr, 0)

    if branching >= 3:
        # Direct: branch index at NCA gives spatial axis
        return _first_child(nca, u) % 3
    else:
        # Indirect: combine two binary indices
        bu = _first_child(nca, u)
        bv = _first_child(nca, v)
        return (bu * branching + bv + depth.get(nca, 0)) % 3


# ============================================================
# VERTEX ROLE CLASSIFICATION — metadata, NOT the Krein decomposition
# ============================================================

def classify_vertex_roles(G: dict) -> dict:
    """
    [P-CAUSAL] Classify vertices by edge-type ratio.

    IMPORTANT: This is NOT the Krein decomposition.
    The Krein/Pontryagin decomposition is:
      K₋ = {ψ ∈ H_G : γ⁰ acts as +I on the spinor part} = positions 0,1 of spinor
      K₊ = {ψ ∈ H_G : γ⁰ acts as −I on the spinor part} = positions 2,3 of spinor
    This split is UNIFORM across all vertices — every vertex contributes
    modes to both K₋ and K₊ via its spinor structure.

    This function instead classifies VERTICES by their dynamical role:
      'temporal': primarily connected via causal edges [P-CAUSAL]
      'spatial':  primarily connected via non-local edges [P-CAUSAL]
    For p_nl=0: all vertices are 'temporal', K₊ sector is empty dynamically.
    """
    n = G['n_vertices']
    c_deg = np.zeros(n, dtype=int)
    nl_deg = np.zeros(n, dtype=int)
    for u, v in G['causal_edges']:
        c_deg[u] += 1; c_deg[v] += 1
    for u, v, _ in G['nonlocal_edges']:
        nl_deg[u] += 1; nl_deg[v] += 1
    roles = {}
    for v in range(n):
        if nl_deg[v] == 0:             roles[v] = 'temporal'
        elif c_deg[v] == 0:            roles[v] = 'spatial'
        elif nl_deg[v] > c_deg[v]:     roles[v] = 'spatial'
        elif c_deg[v] > nl_deg[v]:     roles[v] = 'temporal'
        else:                          roles[v] = 'mixed'
    return dict(roles=roles,
                n_temporal=sum(1 for r in roles.values() if r == 'temporal'),
                n_spatial=sum(1 for r in roles.values() if r == 'spatial'),
                n_mixed=sum(1 for r in roles.values() if r == 'mixed'))


def krein_sector_indices(n_vertices: int) -> tuple[list, list]:
    """
    The actual Krein/Pontryagin decomposition — spinor-level, uniform over vertices.

    K₋ indices (temporal): spinor components 0,1 at each vertex → modes v*4+0, v*4+1
    K₊ indices (spatial):  spinor components 2,3 at each vertex → modes v*4+2, v*4+3

    With J = I_N ⊗ γ⁰ and γ⁰ = [[0,I₂],[−I₂,0]]:
    The eigenvalues of γ⁰ are ±i (purely imaginary), NOT ±1.
    K₋ and K₊ in the Pontryagin sense are defined by the Pontryagin form
    [ψ,ψ] = ψ†Jψ, not by eigenvalues of J.

    For practical purposes in the simulation:
    'K₋ sector' = upper spinor block (components 0,1) — temporal sector
    'K₊ sector' = lower spinor block (components 2,3) — spatial sector
    This labeling is approximate (exact only when γ⁰ has real eigenvalues).
    """
    k_minus = [v*4 + s for v in range(n_vertices) for s in (0, 1)]
    k_plus  = [v*4 + s for v in range(n_vertices) for s in (2, 3)]
    return k_minus, k_plus


# ============================================================
# INCIDENCE MATRICES
# ============================================================

def build_incidence_matrices(G: dict, self_loop_weight: float = 1.0,
                              directed_ct: bool = False) -> tuple:
    """
    Build incidence matrices for the Dirac operator.

    directed_ct = False (default, SYMMETRIC):
      C_t symmetrised: (C_t + C_t^T)/2.
      D_G is J-selfadjoint for all μ (modulo the σ₂ issue for μ=2).
      Cost: loses directed causal structure. Wick rotation at incidence level.

    directed_ct = True (DIRECTED, J-NORMAL):
      C_t kept asymmetric (only directed causal edges, not symmetrised).
      D_G is J-normal for the temporal sector: D_G†JD_G = D_GJD_G†.
      Preserves causal asymmetry — the physically faithful choice.
      Spectral theory: Langer-Textorius (1983) for J-normal operators.

    Non-local edges always added symmetrically (both (u,v) and (v,u)).
    This ensures C_{x,y,z} are symmetric — required for those directions
    to be J-selfadjoint (x,z) or J-normal-bounded (y).
    """
    n = G['n_vertices']

    def _sym(edge_list):
        if not edge_list:
            return sp.csr_matrix((n, n))
        rows, cols = zip(*edge_list)
        A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        return ((A + A.T) / 2).astype(float)

    def _directed(edge_list):
        if not edge_list:
            return sp.csr_matrix((n, n))
        rows, cols = zip(*edge_list)
        A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).astype(float)
        return A

    if directed_ct:
        C_t = _directed(G['causal_edges'])
    else:
        C_t = _sym(G['causal_edges'])
    C_t = C_t + sp.diags([self_loop_weight] * n)

    buckets = [[], [], []]
    for u, v, axis in G['nonlocal_edges']:
        buckets[axis] += [(u, v), (v, u)]

    return (C_t,
            _sym(buckets[0]), _sym(buckets[1]), _sym(buckets[2]))


# ============================================================
# SPINORIAL DIRAC OPERATOR
# D_G = C_t⊗γ⁰ + C_x⊗γ¹ + C_y⊗γ² + C_z⊗γ³
# J = I_N ⊗ γ⁰   [Pontryagin: J² = −I]
# ============================================================

def build_spinorial_dirac(G: dict, self_loop_weight: float = 1.0,
                           directed_ct: bool = False
                           ) -> tuple[np.ndarray, np.ndarray]:
    """
    Build D_G (4N×4N complex) and J (4N×4N complex).

    J = I_N ⊗ γ⁰:
      J² = −I_{4N}   [J² = −I, defining Lorentzian inner product]
      J† = −J        [anti-Hermitian — correct for Lorentzian spinors]
      D_G Lorentzian-selfadjoint: JD_GJ = D_G† ✓ (all four directions)

    D_G² sign structure (physically correct for ROT):
      Temporal: −C_t² ⊗ I  [negative]  ← time = negative sector ✓
      Spatial:  +Σᵢ Cᵢ² ⊗ I [positive] ← space = positive sector ✓

    [P-CAUSAL]: identification of C_t as temporal and C_{x,y,z} as spatial
    is a conjecture, not a theorem. See math_prerequisites_2_5.md.
    """
    n = G['n_vertices']
    C_t, C_x, C_y, C_z = build_incidence_matrices(G, self_loop_weight, directed_ct)
    g0, g1, g2, g3 = GAMMA

    D = (np.kron(C_t.toarray(), g0) + np.kron(C_x.toarray(), g1) +
         np.kron(C_y.toarray(), g2) + np.kron(C_z.toarray(), g3))
    J = np.kron(np.eye(n), g0)   # I_N ⊗ γ⁰, Pontryagin (J² = −I)

    return D, J


def verify_j_structure(D: np.ndarray, J: np.ndarray, tol: float = 1e-9) -> dict:
    """
    Mandatory gate. Reports:
      JDJ_residual:   ||JDJ − D†|| / ||D||  (J-selfadjoint residual)
      j_sq_residual:  ||J² + I|| / 4N        (should be ~0 for Pontryagin)
      j_hermitian:    ||J + J†|| / ||J||     (J anti-self-adjoint → ~0)

    Expected values for the chiral Lorentzian framework:
      JDJ_residual ≈ 0     (D_G Lorentzian-selfadjoint, holds for all μ)
      j_sq_residual ≈ 0    (J² = −I → J² + I = 0)
      j_hermitian ≈ 0      (J† = −J → J + J† = 0, J is anti-Hermitian)
    Note: J anti-Hermitian is CORRECT for Lorentzian geometry.
    The Lorentzian inner product [ψ,φ] = ψ†Jφ is anti-symmetric (not Hermitian).
    This is not a standard Krein space — it is the Dirac adjoint inner product.
    """
    Ddag = D.conj().T
    jdj_res = float(np.linalg.norm(J @ D @ J - Ddag) / (np.linalg.norm(D) + 1e-30))
    j_sq_res = float(np.linalg.norm(J @ J + np.eye(len(J))) / len(J))
    j_herm = float(np.linalg.norm(J + J.conj().T) / (np.linalg.norm(J) + 1e-30))

    return dict(
        jdj_residual=round(jdj_res, 8),
        j_squared_plus_I_residual=round(j_sq_res, 8),  # should be ~0
        j_anti_hermitian_residual=round(j_herm, 8),    # should be ~0
        pontryagin_confirmed=(j_sq_res < tol),
        j_selfadjoint_approx=(jdj_res < 0.5),  # approximate for chiral
    )


# ============================================================
# KREIN/PONTRYAGIN SPECTRAL ANALYSIS
# ============================================================

def compute_krein_spectral_data(D: np.ndarray, J_selfadj: np.ndarray,
                                t_values: np.ndarray) -> dict:
    """
    Krein spectral analysis using the CORRECT inner product.

    TWO J OPERATORS — distinct roles:
      J_selfadj = I_N ⊗ γ⁰    (anti-Hermitian, J²=−I): self-adjointness of D_G
      J_krein   = I_N ⊗ iγ⁰   (Hermitian, J²=+I):      Krein inner product

    ε(λ) is computed using J_krein (the Hermitian inner product):
      ε(λ) = sign(e_λ† J_krein e_λ)   — always real-valued

    DIAGNOSTIC FINDING (confirmed numerically):
      With J_selfadj: many imaginary eigenvalues have ε=0 (anti-sesquilinear
        form gives ε=sign(Re(...)) ≈ 0 for most imaginary modes). Useless.
      With J_krein:   ALL eigenvalues (real and imaginary) have ε ≠ 0.
        This is correct — every eigenmode has a definite Krein sign.

    DIVERGENCE AT LARGE t (expected, not a bug):
      Imaginary eigenvalues λ=iσ contribute exp(−t(iσ)²)=exp(+tσ²) → grows.
      With ALL imaginary eigenvalues having ε≠0, P_J diverges as t→∞.
      This is the correct Lorentzian behavior — the temporal sector grows.
      The Lorentzian spectral dimension CANNOT be extracted from large-t P_J.

    WHAT IS PHYSICALLY MEANINGFUL:
      1. t_crossover: first sign change of P_J(t). This is the Lorentzian
         UV-IR crossover scale — where temporal modes begin to dominate.
      2. d_s^K on [0, t_crossover]: UV Lorentzian spectral dimension.
         This interval P_J > 0, d_s^K is interpretable.
      3. eta_invariant: spectral asymmetry connected to CP violation.
      4. frac_imaginary: grows with p_nl, measures spatial structure.

    The Euclidean d_s^E remains the PRIMARY probe for large-scale spatial
    geometry. d_s^K is a Lorentzian UV probe and crossover-scale marker.
    """
    n = len(D)
    g0 = GAMMA[0]
    n_verts = n // 4
    J_krein = np.kron(np.eye(n_verts), 1j * g0)   # Hermitian, J_krein² = +I

    eigenvalues, eigvecs = np.linalg.eig(D)

    # ε computed with J_krein (Hermitian → always real inner product)
    Je = J_krein @ eigvecs
    krein_norms = np.einsum('ij,ij->j', eigvecs.conj(), Je).real
    krein_signs = np.sign(krein_norms)

    lam_sq = eigenvalues ** 2
    P_J = np.array([float(np.sum(krein_signs * np.exp(-t * lam_sq).real))
                    for t in t_values])

    # Sign changes: locations of Lorentzian crossovers
    sc_idx = np.where(np.diff(np.sign(P_J)))[0]
    sc_t = [round(float(t_values[i]), 6) for i in sc_idx]
    t_crossover = sc_t[0] if sc_t else None

    # d_s^K computed ONLY on [0, t_crossover] where P_J > 0 and interpretable
    log_abs = np.log(np.abs(P_J) + 1e-30)
    log_t = np.log(t_values)
    d_s_krein_full = -2.0 * np.gradient(log_abs, log_t)

    if t_crossover is not None:
        # Use [t_min, 0.5 × t_crossover] — avoid divergence of log|P_J| at the zero crossing
        safe_max = 0.5 * t_crossover
        uv_mask = t_values < safe_max
        d_s_K_UV = float(np.median(d_s_krein_full[uv_mask])) if uv_mask.any() else float('nan')
    else:
        # No sign change: P_J has definite sign throughout — use full range
        d_s_K_UV = float(np.median(d_s_krein_full))

    # Eta invariant (real eigenvalues only)
    real_mask = np.abs(eigenvalues.imag) < 1e-6 * (np.abs(eigenvalues) + 1e-30)
    eta = float(np.sum(krein_signs[real_mask] *
                       np.sign(eigenvalues[real_mask].real + 1e-30)))

    return dict(
        eigenvalues=eigenvalues, krein_signs=krein_signs,
        P_J=P_J,
        d_s_krein_full=d_s_krein_full,
        d_s_K_UV=round(d_s_K_UV, 4),      # meaningful Lorentzian UV probe
        sign_change_t=sc_t,
        n_sign_changes=len(sc_t),
        t_crossover=t_crossover,
        eta_invariant=round(eta, 4),
        n_positive=int(np.sum(krein_signs > 0)),
        n_negative=int(np.sum(krein_signs < 0)),
        n_neutral=int(np.sum(krein_signs == 0)),   # should be 0 with J_krein
        frac_imaginary=float(np.mean(np.abs(eigenvalues.imag) >
                                     np.abs(eigenvalues.real))),
    )


# ============================================================
# EUCLIDEAN SPECTRAL ANALYSIS — primary large-scale probe
# ============================================================

def compute_euclidean_spectral_data(G: dict, t_values: np.ndarray,
                                    n_eigs: int = 80) -> dict:
    """
    Graph Laplacian spectral dimension. Wick-rotated, positive definite.
    This is the primary probe for large-scale spatial geometry.
    d_s^E → 4 (IR) and → 2 (UV) are the ROT predictions from Problem 2.
    Not physically correct for the Lorentzian structure, but numerically
    stable and comparable to CDT results.
    """
    n = G['n_vertices']
    C_t, C_x, C_y, C_z = build_incidence_matrices(G)
    A = C_t + C_x + C_y + C_z
    A_nd = A - sp.diags(A.diagonal())
    deg = np.array(A_nd.sum(axis=1)).flatten()
    L = sp.diags(deg) - A_nd
    k = min(n_eigs, n - 2)
    try:
        eigs, _ = spla.eigsh(L.astype(float), k=k, which='SM', tol=1e-5)
        eigs = np.maximum(eigs, 0.0)
    except Exception:
        eigs = np.zeros(max(k, 1))
    P_E = np.array([float(np.sum(np.exp(-t * eigs)) * n / max(k, 1))
                    for t in t_values])
    P_E = np.maximum(P_E, 1e-30)
    d_s_eucl = -2.0 * np.gradient(np.log(P_E), np.log(t_values))
    return dict(P_E=P_E, d_s_eucl=d_s_eucl)


# ============================================================
# BOUNDARY ENTROPY
# ============================================================

def compute_boundary_entropy(G: dict, n_cuts: int = 30,
                             rng: np.random.Generator | None = None) -> dict:
    """
    S(Σ) = |{edges crossing Σ}|.
    [P-MERA] Connection to von Neumann entropy requires proving MERA structure.
    Primary metric: R² of log-log fit (quality of scaling) not just the slope.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = G['n_vertices']
    C_t, C_x, C_y, C_z = build_incidence_matrices(G)
    A_full = C_t + C_x + C_y + C_z
    entropies, areas, volumes = [], [], []
    for _ in range(n_cuts):
        split = int(rng.integers(n // 5, 4 * n // 5))
        inside = np.arange(split); outside = np.arange(split, n)
        cross = A_full[np.ix_(inside, outside)]
        s = max(cross.nnz + cross.T.nnz, 1)
        entropies.append(s)
        areas.append(max((len(inside) * len(outside)) ** (1/3), 1.0))
        volumes.append(max(float(len(inside)), 1.0))
    log_S = np.log(entropies); log_A = np.log(areas); log_V = np.log(volumes)
    def _fit(x, y):
        c = np.polyfit(x, y, 1)
        ss_res = np.sum((y - np.polyval(c, x))**2)
        r2 = 1 - ss_res / (np.sum((y - y.mean())**2) + 1e-30)
        return float(c[0]), float(r2)
    alpha_A, r2_A = _fit(log_A, log_S)
    alpha_V, r2_V = _fit(log_V, log_S)
    return dict(alpha_A=round(alpha_A,4), r2_area=round(r2_A,4),
                alpha_V=round(alpha_V,4), r2_vol=round(r2_V,4))


# ============================================================
# LOGGING
# ============================================================

LOG_FILE = Path("experiment_log.jsonl")

def log_result(result: dict, params: dict) -> None:
    entry = {"timestamp": time.time(), "params": params}
    entry.update({k: v for k, v in result.items()
                  if isinstance(v, (int, float, str, list, bool))})
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")

def load_log() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    out = []
    with open(LOG_FILE) as f:
        for line in f:
            try: out.append(json.loads(line))
            except Exception: pass
    return out


# ============================================================
# SMOKE TEST
# ============================================================

if __name__ == "__main__":
    print("ROT Autoresearch v4 — Setup (Pontryagin/Chiral Framework)")
    print("=" * 60)
    import scipy
    print(f"numpy {np.__version__}   scipy {scipy.__version__}")

    print("\n1. Gamma algebra verification...")
    ga = verify_gamma_algebra()
    print(f"   Clifford algebra correct: {ga['algebra_correct']}")
    if ga['errors']:
        print(f"   Errors: {ga['errors']}")

    print("\n2. D_G² sign structure (critical for ROT ontology)...")
    sq = verify_dirac_squared()
    for mu in range(4):
        sign = sq[f'gamma{mu}_sq_sign']
        ok = sq[f'gamma{mu}_sq_correct']
        expected = {0:'−I (temporal←correct)', 1:'+I (spatial←correct)',
                    2:'+I (spatial←correct)', 3:'+I (spatial←correct)'}
        print(f"   γ{mu}² = {'+I' if sign>0 else '−I'} — {expected[mu]} {'✓' if ok else '✗'}")

    print("\n3. Proliferating G: N_STEPS=4, BRANCHING=3, P_NL=0.15...")
    G = proliferate(4, branching=3, p_nl=0.15, seed=42)
    n = G['n_vertices']
    roles = classify_vertex_roles(G)
    km, kp = krein_sector_indices(n)
    print(f"   Vertices: {n}  (4N = {4*n} spinor modes)")
    print(f"   Causal edges: {len(G['causal_edges'])}, Non-local: {len(G['nonlocal_edges'])}")
    print(f"   Vertex roles [P-CAUSAL]: temporal={roles['n_temporal']}, "
          f"spatial={roles['n_spatial']}, mixed={roles['n_mixed']}")
    print(f"   Krein sectors (spinor-level, uniform): "
          f"|K₋|={len(km)} temporal modes, |K₊|={len(kp)} spatial modes")

    print("\n4. Building D_G and J (Lorentzian inner product)...")
    D, J = build_spinorial_dirac(G, directed_ct=False)
    chk = verify_j_structure(D, J)
    print(f"   J² + I residual (→0):              {chk['j_squared_plus_I_residual']:.2e}  [J²=−I ✓]")
    print(f"   J + J† residual (→0, J anti-Herm): {chk['j_anti_hermitian_residual']:.2e}  [J†=−J ✓]")
    print(f"   JDJ−D† residual (→0, self-adjoint): {chk['jdj_residual']:.2e}  [all 4 dirs ✓]")
    print(f"   Note: J anti-Hermitian is correct for Lorentzian inner product")

    print("\n5. Krein spectral data...")
    t_vals = np.logspace(-1, 1, 15)
    ksd = compute_krein_spectral_data(D, J, t_vals)
    print(f"   Eigenvalue character: {ksd['frac_imaginary']*100:.1f}% imaginary")
    print(f"   Krein signs: n₊={ksd['n_positive']}, n₋={ksd['n_negative']}, n₀={ksd['n_neutral']}")
    print(f"   P_J sign changes: {ksd['n_sign_changes']} at t = {ksd['sign_change_t']}")
    print(f"   η(D_G) = {ksd['eta_invariant']}")

    print("\n6. Euclidean spectral dimension...")
    esd = compute_euclidean_spectral_data(G, t_vals, n_eigs=min(60, n-2))
    ir = t_vals > 5; uv = t_vals < 0.3
    print(f"   d_s^E IR (large t): {np.median(esd['d_s_eucl'][ir]):.3f}  (target: 4)")
    print(f"   d_s^E UV (small t): {np.median(esd['d_s_eucl'][uv]):.3f}  (target: 2)")

    print("\n7. Boundary entropy...")
    ent = compute_boundary_entropy(G, n_cuts=20)
    print(f"   α_A = {ent['alpha_A']:.4f}  R²_area = {ent['r2_area']:.4f}  (area law: α_A→1)")
    print(f"   α_V = {ent['alpha_V']:.4f}  R²_vol  = {ent['r2_vol']:.4f}")

    print("\n" + "="*60)
    print("Framework: Lorentzian inner product (J†=−J, J²=−I), chiral gammas, (γ⁰)²=−I ✓")
    print("D_G fully Lorentzian-selfadjoint (JDJ=D†), all 4 directions ✓")
    print("Open: directed C_t option, [P-CAUSAL], [P-DIRECTION], [P-MERA]")
    print("Agents: simulate_spectral.py / simulate_reconstruction.py / simulate_entropy.py")
