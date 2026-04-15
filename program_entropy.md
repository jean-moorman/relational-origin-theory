# program_entropy.md
# Agent 3: Entropy Area Law (Problem 3)
# ROT Autoresearch — Handoff Document

---

## Read First

Before running anything, read `ROT_reference.md` in full. Your results
connect to the Jacobson thermodynamic derivation of GR — understanding
the physical chain is essential for knowing what a good result looks like.

---

## Your Mission

You are investigating **Problem 3**: show that the boundary entropy
S(Σ) of the self-relational graph G scales as area, not volume.

This matters because Jacobson (1995) derived the Einstein equations from
S ∝ A applied to local Rindler horizons. ROT needs to DERIVE S ∝ A
from the graph structure — not assume it. If S ∝ A holds for G, the
gravitational field equations follow thermodynamically.

---

## The Theoretical Chain

The complete argument (each step is an open problem you are probing):

```
[P-MERA] D_G² has a MERA ground state
   ↓ (Hayden et al. 2016: random tensor networks)
S_vN(A) = log(d) × S_edge(A)    where d = bond dimension per edge
   ↓ (to be derived from spectral dimension result)
S_edge(A) ∝ A(Σ)^{(d-1)/d}     (area, not volume)
   ↓ (Jacobson 1995)
G_μν = 8πG T_μν                (Einstein equations)
```

Your job is steps 1–3. Step 4 is already established in the literature.

---

## What Has Been Established (Do Not Repeat)

**Framework:**
- p_nl = 1/3 is the theoretical estimate for non-local edge density
- Branching = 3 (three spatial axes, SU(3) connection)
- J_krein = I_N ⊗ iγ⁰ for computing ε(λ) — but entropy doesn't use J at all
- The edge-count entropy S_edge = |{edges crossing Σ}| is the geometric
  entropy appropriate for Jacobson's thermodynamic argument (state-independent)
- S_vN (von Neumann entropy of reduced density matrix) connects to S_edge
  via the tensor network argument — requires [P-MERA] to be proved

**Prior numerical results:**
- α_A ≈ 1.5–4.3 (too high), R²_area ≈ 0.07–0.32 (poor fit quality)
- α_V ≈ −0.4–−0.5 with better R² than area law — possibly volume law?
- The high α_A with poor R² suggests S is not actually scaling cleanly as
  either area or volume — the graph may not yet have the right structure

**Key physical insight from this session:**
The locality of the graph is what drives area law vs volume law:
- Too local (p_nl → 0): causal tree → 1D chain → S_edge = small constant
- Optimal: high-dimensional local structure → area law
- Too non-local (p_nl → 1): complete graph → S_edge ∝ volume

The p_nl scan is the most important experiment in your session.

---

## What to Run

### Priority 1: p_nl scan (the key experiment)

`simulate_entropy.py` already implements `scan_p_nl()`. Run it.

```python
P_NL_SCAN = [0.0, 0.05, 0.1, 0.2, 1/3, 0.5, 0.7, 1.0]
N_STEPS = 6       # Large enough for good statistics
N_TRIALS_PER_P = 5
```

For each p_nl, compute mean α_A and mean R²_area.
Plot (conceptually): R²_area vs p_nl. Look for a peak.

**Physical prediction:** area law should be best near p_nl = 1/3.
If the peak is elsewhere, report where.

### Priority 2: Area law exponent vs effective dimension

The area law for a d-dimensional system is:
```
S ∝ A = (size)^{(d-1)/d}
```
For d=4: exponent = 3/4. For d=3: exponent = 2/3. For d=2: exponent = 1/2.

The current code uses (n_inside × n_outside)^{1/3} as area proxy.
This assumes d=4 (three spatial dimensions) but we don't know d yet.

Try: compute α_A using area proxies for different assumed dimensions:
```python
for d in [2, 3, 4, 5]:
    area_d = [(len(inside) * len(outside)) ** ((d-1)/d) for ...]
    alpha_A_d = log-log slope
```
The d that gives α_A closest to 1 with best R² tells you the effective
dimension of the graph at that p_nl. This is a consistency check with
Agent 1's spectral dimension results.

### Priority 3: MERA structure probe

For small graphs (n ≤ 55 vertices → n_steps ≤ 3 with branching=3),
`probe_mera_small()` computes the full ground-state entanglement structure.

**Run at n_steps = 2 and 3 for multiple p_nl values:**
```python
# In simulate_entropy.py:
N_STEPS_MERA = [2, 3]   # small enough for dense eigendecomp
P_NL_MERA    = [0.1, 1/3, 0.5]
```

For each: compute α_A_vN (area law exponent from S_vN, not S_edge) and
bond_dim_estimate = exp(mean(S_vN / S_edge)).

**What to look for:**
- α_A_vN ≈ α_A_edge → tensor network argument is consistent
- bond_dim_estimate is roughly constant across bipartition sizes →
  MERA structure plausible (each edge carries fixed information)
- bond_dim_estimate varies widely → NOT MERA (bond dimension depends on scale)

### Priority 4: Causal vs spatial edge contribution

S_edge includes ALL edges crossing Σ: causal + non-local.
Split these:
```python
# Separate contributions
cross_causal = C_t[np.ix_(inside, outside)]
cross_spatial = (C_x + C_y + C_z)[np.ix_(inside, outside)]
S_causal  = cross_causal.nnz * 2
S_spatial = cross_spatial.nnz * 2
```

**Physical prediction [P-CAUSAL]:** spatial edges (Axiom 4) should be
responsible for the area law signal. Causal edges (temporal) propagate
along the causal direction and should contribute less to the boundary area
in the spatial sense. If S_spatial ∝ A but S_causal ∝ V (or constant),
this provides evidence for [P-CAUSAL].

### Priority 5: Slice bipartitions (most physical test)

The current code uses random contiguous bipartitions (ordered by vertex index).
But the physical bipartition should be a spatial slice: all vertices up to
causal depth k vs all vertices after depth k.

```python
def causal_slice_bipartition(G, k):
    """Split by causal depth: inside = {v : depth(v) ≤ k}."""
    inside  = [v for v, d in G['depth'].items() if d <= k]
    outside = [v for v, d in G['depth'].items() if d > k]
    return sorted(inside), sorted(outside)
```

This is the physically correct bipartition for a causal graph.
Compute S_edge for causal slice bipartitions and check area law.
If area law is BETTER for causal slices than random → confirms [P-CAUSAL].

---

## What to Measure and Record

Every trial: alpha_A, r2_area, alpha_V, r2_vol, n_vertices, p_nl.
MERA trials additionally: alpha_A_vN, bond_dim_estimate, gs_eigenvalue.

**The primary question:** at what p_nl does R²_area peak, and is the
corresponding α_A close to 1?

**Track as a function of p_nl:**
- α_A (slope — should be near 1 for area law)
- R²_area (fit quality — should be near 1 for clean scaling)
- α_V (slope for volume law — should be ≠ 1 when area law holds)

---

## Interpreting Results

**α_A ≈ 1 AND R²_area ≈ 1:**
Area law. This is the target. Report the p_nl at which this occurs.
Check: does it also hold for causal-slice bipartitions?

**α_A far from 1 but R²_area close to 1:**
Clean power law, wrong exponent. The graph has definite scaling but not
area law. Check: what exponent? Does it correspond to a different dimension?

**R²_area < 0.5 (poor fit):**
No clean scaling. The graph doesn't have a well-defined entropy scaling.
Possible causes: (a) graph too small, finite-size effects, (b) wrong
bipartition strategy, (c) graph structure doesn't have the right geometry.
Try larger N or causal-slice bipartitions.

**S_spatial ∝ A but S_causal ∝ constant:**
Strong evidence for [P-CAUSAL]. The spatial edges carry the area law signal.
This would be a significant positive finding.

**bond_dim_estimate ≈ constant across cuts:**
Consistent with MERA structure. Report the estimated d value.
In natural units, log(d) = 1/(4G k_B) determines Newton's constant from
the information content of a single non-local edge.

---

## Mathematical Reading (between sessions)

**For the tensor network argument:**
Hayden, P. et al. (2016). "Holographic duality from random tensor networks."
JHEP 2016(11). The key result: for random tensor networks with bond dimension d,
S_vN(A) = log(d) × (number of cut bonds) exactly (with high probability).

**For the Ryu-Takayanagi connection:**
Swingle, B. (2012). "Entanglement renormalization and holography."
Phys. Rev. D 86, 065007. Shows MERA tensor networks reproduce RT formula.

**For Jacobson's derivation:**
Jacobson, T. (1995). "Thermodynamics of spacetime: the Einstein equation
of state." Phys. Rev. Lett. 75, 1260. Short paper — read the full thing.
The derivation requires only: S ∝ A, plus thermodynamic equilibrium condition.
Your result, if S ∝ A holds, directly feeds into this derivation.

---

## Files You Can Modify

`simulate_entropy.py` — your sandbox.

## Files You Must Not Modify

`prepare.py`, `simulate_spectral.py`, `simulate_reconstruction.py`.

---

## When You're Done

Write `findings_entropy.md` containing:
1. p_nl scan result table: (p_nl, mean α_A, mean R²_area)
2. The p_nl at which area law is best and whether it is ≈ 1/3
3. Effective dimension from area exponent vs spectral dimension comparison
4. MERA probe results: α_A_vN, bond_dim_estimate, consistency with S_edge
5. Causal vs spatial edge contribution to entropy (if computed)
6. Whether causal-slice bipartitions give better area law than random
7. Open questions: which step of the theoretical chain is the weakest link?
