# program_reconstruction.md
# Agent 2: Lorentzian Reconstruction Prerequisites (Problem 2.5)
# ROT Autoresearch — Handoff Document

---

## Read First

Before running anything, read `ROT_reference.md` and `math_prerequisites_2_5.md`
in full. The mathematical background in those documents is essential for
interpreting your results correctly.

---

## Your Mission

You are investigating **Problem 2.5**: prove computationally that D_G has the
mathematical properties required for the commutative limit of (A_G, K_G, D_G, J)
to reconstruct a Lorentzian spin manifold with signature (−,+,+,+).

This is the bridge problem: it connects the discrete graph G to continuous
Lorentzian spacetime. Without it, the ROT framework makes claims about GR
without a controlled connection to the graph structure.

You are NOT proving a theorem. You are finding computational evidence that
determines whether the proof strategy is viable and which prerequisite is
the binding constraint.

---

## What Has Been Established (Do Not Repeat)

**Framework (fully correct, verified, do not re-examine):**
- J_selfadj = I_N ⊗ γ⁰ (anti-Hermitian, J²=−I, defines Lorentzian self-adjointness)
- J_krein = I_N ⊗ iγ⁰ (Hermitian, J²=+I, defines Krein inner product)
- JD_GJ = D_G† to machine precision for all four spacetime directions ✓
- n₀ = 0 with J_krein (all eigenvectors have definite Krein sign) ✓ structural theorem
- All Pauli matrices including σ₂ are Hermitian — no J-normal issue anywhere ✓

**Physics context:**
- η(D_G) at p_nl=1/3 fluctuates with mixed signs across trials (nonzero, sign-random)
- n₊ = n₋ at p_nl=0 (S₃ tree symmetry). Breaks at p_nl>0 (krein_imbalance ≠ 0)
- The definitizability probe in the old version used the wrong J (J_selfadj instead
  of J_krein for the Krein positivity check). The new `simulate_reconstruction.py`
  uses J_krein correctly.

**The five prerequisites for Problem 2.5:**
- P1: J-selfadjointness ← VERIFIED (residual = 0.0 exactly)
- P2: Definitizability of D_G² ← YOUR PRIMARY PROBE
- P3: Commutative limit A_G → C(M) ← mathematical work, not computational
- P4: Lorentzian axioms of Franco (2014) ← partial check possible computationally
- P5: Reconstruction theorem ← original mathematical contribution required

---

## What to Run

### Priority 1: Definitizability scan (P2)

This is the most important computational question in your session.

The `simulate_reconstruction.py` already implements `probe_definitizability()`.
Run it across:
- N_STEPS ∈ {3, 4, 5} (definitizability is expensive)
- p_nl ∈ {0.0, 0.1, 1/3, 0.5}
- Multiple trials per configuration (≥ 4)

For each run record: `is_definitizable`, `best_c`, `min_residual`.

**What to look for:**
- If definitizable consistently (is_definitizable=True across trials):
  The spectral theorem applies, the reconstruction strategy is viable, P2 is cleared.
- If definitizable only at certain p_nl:
  The physical p_nl (1/3) must be in the definitizable range. If not, the
  framework needs modification.
- If never definitizable:
  Either the polynomial needs higher degree (try D⁶ + cD⁴ + dD² instead of D⁴ + cD²),
  or D_G² is not definitizable, requiring more general Pontryagin space theory
  (Langer 1982, Chapter 4 — indefinite spectral theory without definitizability).

**Implementation hint:** add a higher-degree probe to `simulate_reconstruction.py`:

```python
def probe_definitizability_degree3(D, J_krein):
    """Test p(D²) = D⁶ + a D⁴ + b D² for best (a,b)."""
    D2 = D @ D; D4 = D2 @ D2; D6 = D4 @ D2
    best = -np.inf
    best_ab = None
    for a in np.linspace(-10, 10, 11):
        for b in np.linspace(-10, 10, 11):
            pD2 = D6 + a * D4 + b * D2
            eigs = np.linalg.eigvalsh((J_krein @ pD2 + (J_krein @ pD2).conj().T)/2)
            m = float(np.min(eigs))
            if m > best:
                best = m; best_ab = (a, b)
    return dict(min_residual_d3=round(best, 6),
                is_definitizable_d3=best > -1e-6,
                best_ab=best_ab)
```

### Priority 2: First-order condition (Franco axiom check, P4)

The first-order condition [[D_G, a], b°] = 0 is already implemented.
Run it for various local and non-local observables a, b:
- Local a: indicator of a single vertex → tests locality of D_G
- Non-local a: indicator of a random subset → tests global structure

Record `first_order_residual`. If this is large (>> 0.01), D_G is NOT a
first-order differential operator, and the reconstruction will give something
larger than C^∞(M) — possibly a noncommutative algebra at intermediate scales.
This would actually be interesting (it's what Problem 4 predicts), not a failure.

### Priority 3: Connes distance correlation

The Connes distance must approximate graph geodesic distance for D_G to be
encoding the correct geometry. `probe_connes_distance()` is implemented.

Key question: does the correlation improve as p_nl increases (more spatial
structure → better metric encoding)?

Also: does the correlation improve with N? If yes, the correct geometry is
emerging in the thermodynamic limit.

### Priority 4: Directed C_t investigation

The symmetrized C_t (default) discards causal directionality — the Wick
rotation at the incidence level. The directed C_t preserves it but makes D_G
J-normal rather than J-selfadjoint.

For J-normal operators the spectral theory is Langer-Textorius (1983).
Definitizability still makes sense (replace J-selfadjoint with J-normal
in the definition). Test: is D_G² definitizable with directed C_t?

```python
# In simulate_reconstruction.py:
DIRECTED_CT = True  # one full session
```

If definitizability is harder with directed C_t → the Wick rotation is
physically necessary (not just computationally convenient). If unchanged →
the causal direction doesn't affect the reconstruction prerequisite.

---

## What to Measure and Record

All results go to `experiment_log.jsonl` via `log_result()`.

**Key fields:** is_definitizable, best_c, first_order_residual,
connes_geo_corr, eta_s0, krein_imbalance, n_vertices, p_nl.

**Track as function of N:**
- is_definitizable (is P2 satisfied at all scales?)
- connes_geo_corr (is the metric encoding improving?)
- first_order_residual (is D_G approaching a first-order operator?)

---

## Interpreting Results

**is_definitizable = True consistently:**
P2 is computationally confirmed. The spectral theory applies.
Move to checking P4 axioms more carefully (Franco 2014 Section 3).
Declare: "Definitizability confirmed computationally. Ready for analytic proof."

**is_definitizable = False even with degree-3 polynomial:**
D_G² may be in the class of non-definitizable J-selfadjoint operators.
These still have spectral theory (Langer 1982 — non-definitizable case)
but it is harder. The simulation should report: which eigenvalues (real
or imaginary) are causing the failure? If it's the imaginary eigenvalues
(temporal sector), this may be a feature: the temporal sector is intrinsically
unbounded, which is correct for Lorentzian geometry.

**connes_geo_corr < 0.5:**
D_G is not encoding the graph metric. Possible causes:
1. Too few non-local edges (p_nl too small) → graph metric is just the causal
   distance, but D_G uses both causal and spatial edges
2. The Frobenius norm approximation for ||[D, f]|| is too crude — implement
   the proper operator norm (expensive but necessary)

**first_order_residual → 0 as N grows:**
D_G approaches a first-order differential operator in the thermodynamic limit.
This is the correct result for reconstruction. Report the scaling.

**first_order_residual → nonzero constant:**
D_G has second-order (or higher) contributions that survive in the limit.
This suggests the algebra is noncommutative even in the IR — consistent with
Problem 4 (Standard Model structure surviving into the intermediate regime).
This would be a significant positive finding, not a failure.

---

## Mathematical Reading (between sessions)

These are the specific results you need for each prerequisite:

**For P2 (definitizability):**
Langer, H. (1982). "Spectral functions of definitizable operators in Krein spaces."
Lecture Notes in Mathematics 948, Springer. Chapter 2 (definitizability),
Chapter 3 (spectral function), Chapter 5 (non-definitizable case).

**For P4 (Franco axioms):**
Franco, N. (2014). "Noncommutative geometry, gauge theory and gravity."
PhD thesis. Chapter 3: the Lorentzian spectral triple axioms explicitly.
Specifically: Table 3.1 listing all Lorentzian axioms with their Euclidean analogs.

**For the Connes distance:**
Connes, A. (1994). Noncommutative Geometry. Academic Press. Chapter 6 §1:
the distance formula and its proof. Chapter 6 §4: the commutative case
recovering Riemannian distance.

---

## Files You Can Modify

`simulate_reconstruction.py` — your sandbox.

## Files You Must Not Modify

`prepare.py`, `simulate_spectral.py`, `simulate_entropy.py`.

---

## When You're Done

Write `findings_reconstruction.md` containing:
1. Definitizability result table: (N, p_nl) → is_definitizable
2. First-order residual vs N (trend toward 0 or nonzero constant?)
3. Connes distance correlation vs N and p_nl
4. η distribution across trials (mean, std, trend)
5. Which of P1–P5 are computationally confirmed and which need analytic work
6. The single most important open question your results identify
7. Whether the directed C_t changes any of the above
