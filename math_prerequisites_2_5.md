# math_prerequisites_2_5.md
# Mathematical Prerequisites for Problem 2.5
# Lorentzian Reconstruction Theorem
# Relational Origin Theory — April 2026

## What Problem 2.5 Claims

> Prove that the commutative limit of the Krein-Lorentzian spectral triple
> (A_G, K_G, D_G, J) reconstructs a Lorentzian spin manifold (M, g)
> with metric signature (−, +, +, +).

This is the bridge between the discrete graph G and continuous Lorentzian
spacetime. Without it, the ROT framework has a discrete combinatorial
object on one side and claims about GR and QM on the other, with no
controlled connection between them.

---

## Why This Is Necessary (and Hard)

Connes' reconstruction theorem (2008) proves: any commutative spectral
triple (A, H, D) satisfying seven axioms is equivalent to a Riemannian
spin manifold. The theorem is for **Euclidean** (positive definite) geometry.

The Lorentzian version is not proved in full generality. Several partial
results exist (listed below). ROT requires proving it for the specific
spectral triple (A_G, K_G, D_G, J) built from the proliferation graph G.

---

## The Five Mathematical Prerequisites

These are ordered: each depends on the previous.

---

### P1. J-Selfadjointness of D_G on K_G

**What it means:**
The Dirac operator D_G must satisfy `[D_G f, g] = [f, D_G g]` for all
f, g ∈ K_G, where [·,·] is the Krein inner product.

Equivalently (in terms of Hilbert space adjoint): `J D_G J = D_G†`

**Status in ROT:**
For the symmetrised construction (incidence matrices C_μ real symmetric),
J-selfadjointness holds exactly by the algebraic identity for Dirac matrices
(verified in prepare.py smoke test).

For the **directed** causal graph (unsymmetrised C_t), it fails: the causal
direction breaks J-selfadjointness. This is mathematically the content of
the Wick rotation — and the question of whether the directed or symmetrised
version is physically correct is still open.

**What needs to be proved for P1:**
The directed version (Lorentzian) admits a weaker selfadjointness condition:
D_G is J-normal: `D_G† J D_G = D_G J D_G†` (not J-selfadjoint but close).
Investigate: is D_G for the directed graph J-normal? Is there a J-selfadjoint
extension?

**Key references:**
- Bognár (1974). *Indefinite Inner Product Spaces.* Chapter 3.
- Langer (1982). Spectral functions of definitizable operators.
- For Lorentzian Dirac: van den Dungen (2016). Krein spectral triples.

---

### P2. Definitizability of D_G (or D_G²)

**What it means:**
An operator T on a Krein space is definitizable if there exists a
polynomial p with real coefficients such that:
  `[p(T) f, f] ≥ 0` for all f ∈ K_G

For D_G² this means: `[p(D_G²) f, f] ≥ 0` for some p.

**Why it matters:**
Definitizability is the Krein-space analog of positive semi-definiteness.
For J-selfadjoint operators, definitizability implies:
1. The spectrum is real (with possible pairs of non-real eigenvalues that are
   symmetric about the real axis)
2. A functional calculus exists (the spectral theorem holds in a generalised
   sense)
3. The spectral dimension calculation is well-defined

Without definitizability, the spectral theory is much harder (indefinite
spectrum, no functional calculus, sign changes in P_J(t) are uncontrolled).

**Computational probe:**
`simulate_reconstruction.py` tests whether `D_G⁴ + c D_G² ≥_J 0` for some
real c. This is the simplest nontrivial definitizability condition (polynomial
of degree 2 in D_G²).

**What needs to be proved:**
Show that D_G² is definitizable on K_G. A sufficient condition (Pontryagin
spaces): if K_G has finite negative index of inertia (dim K₋ < ∞), then every
J-selfadjoint operator is definitizable. But dim K₋ = |V₋| which is not
finite in general — so this shortcut doesn't apply.

Alternative approach: show that D_G² is "locally definitizable" (definitizable
on each finite truncation G_N of G), then take the limit.

**Key references:**
- Langer & Tretter (2004). Spectral decomposition of some nonselfadjoint
  block operator matrices. *J. Operator Theory.*
- Jonas (1988). On the spectral theory of operators associated with perturbed
  Klein-Gordon and wave type equations.
- Curgus & Langer (1989). A Krein space approach to symmetric ordinary
  differential operators with an indefinite weight function.

---

### P3. The Commutative Limit A_G → C(M)

**What it means:**
As the graph G is coarse-grained (G_N → G as N → ∞), the C*-algebra A_G
of the graph approaches a commutative algebra C(M) — continuous functions
on some topological space M.

**Why it matters:**
The reconstruction theorem works for commutative spectral triples. We need
to establish that the commutative limit exists and is well-defined.

**Precise condition:**
A sequence of matrix algebras A_N approaches C(M) if their Gelfand spectra
(maximal ideal spaces) converge in the Gromov-Hausdorff sense to M.
This is the content of "matrix approximation" results in noncommutative geometry
(Rieffel, Latrémolière).

For G: A_G is the graph C*-algebra (generated by partial isometries along
edges). As G proliferates, A_G grows. The question is whether this sequence
has a well-defined limit and whether that limit is commutative.

**What needs to be proved:**
1. The graph C*-algebra A_G satisfies Rieffel's "convergence of compact
   quantum metric spaces" conditions.
2. The limit is commutative — this would follow from the spectral dimension
   result (d_s → 4 implies the large-scale geometry is classical).

**Key references:**
- Rieffel (2004). Gromov-Hausdorff distance for quantum metric spaces.
- Latrémolière (2013). Quantum locally compact metric spaces.
- Connes (1994). *Noncommutative Geometry.* Chapter 6.

---

### P4. Lorentzian Spectral Triple Axioms

**What it means:**
For the reconstruction theorem to apply, the spectral triple (A_G, K_G, D_G, J)
must satisfy a set of axioms analogous to Connes' seven Euclidean axioms but
adapted for Lorentzian signature.

**The Euclidean axioms (Connes 2008):**
1. Dimension: the heat kernel has the right growth
2. Regularity: A and [D,A] ⊂ Dom(|D|^∞)
3. Finiteness: the space of smooth sections is finite projective
4. Reality: existence of a real structure J_real (charge conjugation)
5. First order: [[D,a],b°] = 0
6. Orientability: a Hochschild cycle representing the volume form
7. Poincaré duality: the intersection form is invertible

**Lorentzian modifications (Franco 2014):**
- Axiom 1 is modified: use the J-heat kernel P_J(t) not P(t)
- Axiom 4: the real structure J_real anticommutes with J (the fundamental symmetry)
- Axiom 6 (orientability): Hochschild cycle involves J explicitly
- Axiom 7: Poincaré duality holds in Krein sense

**What needs to be proved:**
Show that (A_G, K_G, D_G, J) satisfies Franco's Lorentzian axioms for
finite G, and that these axioms are preserved in the commutative limit.

**Key references:**
- Franco (2014). Noncommutative geometry, gauge theory and gravity. Thesis.
- van den Dungen, Paschke, Rennie (2016). Pseudo-Riemannian spectral triples
  and the harmonic oscillator. *J. Geom. Phys.*
- Devastato, Martinetti, Sakellariadis (2018). Lorentzian spectral triple.
- Franco & Eckstein (2013). An algebraic formulation of causality.

---

### P5. The Reconstruction Theorem Itself

**What it means:**
Given a commutative spectral triple (C(M), L²(M,S), D, J) satisfying the
Lorentzian axioms (P4), prove that M is a Lorentzian spin manifold with
metric signature (−, +, +, +).

**Current state:**
The Lorentzian reconstruction theorem is NOT proved in full generality.
Partial results:
- Moretti (2003): reconstruction for static spacetimes (no time-dependence)
- Franco (2014): reconstruction axioms stated, theorem proved for the Dirac
  operator on flat Minkowski space
- van den Dungen et al. (2016): Krein spectral triples for Lorentzian
  manifolds — shows the construction is well-defined, but reconstruction
  converse not fully proved

**What ROT would contribute:**
ROT's specific graph construction gives a concrete candidate for the spectral
triple. The reconstruction theorem for this specific case — going from the
commutative limit of A_G to the statement that M is a 3+1D Lorentzian manifold
— would be an original mathematical contribution.

The strategy:
1. Show the commutative limit of A_G is C(M) for some compact M (P3)
2. Show D_G in the commutative limit reduces to the standard Lorentzian
   Dirac operator on M (requires showing C_μ → ∂_μ in the continuum limit)
3. Apply Franco's axioms + partial reconstruction results to identify M
4. Show dim M = 4 (using spectral dimension result from Problem 2)
5. Show metric signature is (−,+,+,+) (using Krein structure, P1-P2)

---

## The Roadmap

```
P1: J-selfadjointness            [computational: verified for symmetric C_μ]
    ↓
P2: Definitizability             [computational probe in simulate_reconstruction.py]
    ↓
P3: Commutative limit A_G→C(M)   [mathematical: Gromov-Hausdorff analysis]
    ↓
P4: Lorentzian axioms            [mathematical: check Franco's conditions on G]
    ↓
P5: Reconstruction theorem       [mathematical: original contribution]
```

P1 is computationally verified.
P2 is being probed numerically.
P3–P5 are the mathematical core of Problem 2.5.

---

## What Agent 2 Should Do

**Session 1 (current compute phase):**
- Run `simulate_reconstruction.py` to check definitizability (P2)
- Vary P_NL: what p_nl produces definitizable D_G?
- Check J-selfadjointness with DIRECTED causal edges (set incidence matrices
  to not be symmetrised) — does it hold or fail?
- Compute Connes distance correlation: does D_G encode the right graph metric?
- Document η(D_G) values — are they nonzero? Do they depend on p_nl?

**Between sessions (reading phase):**
- Read: Franco (2014), Chapter 3 — the Lorentzian axioms explicitly
- Read: van den Dungen (2016), Section 2 — Krein spectral triples
- Read: Langer (1982) — definitizability and spectral functions

**Session 2:**
- Implement Franco's Axioms 1, 4, 5 as numerical checks on (A_G, K_G, D_G, J)
- Implement: does [[D_G, a], b°] = 0 hold approximately for local observables a, b?
- Document what the axiom violations (if any) tell us about G's geometry

**Write:**
`findings_reconstruction.md` — which prerequisites hold, which fail, what
modifications to the framework might be needed.

---

## The Single Most Important Numerical Result

Is D_G² definitizable?

If YES: the spectral theory is well-defined, Problem 2.5 has a clear
proof strategy, and the Krein framework is the right one for ROT.

If NO: either the graph construction needs modification, or the full
problem requires indefinite spectral theory (non-definitizable operators)
which is substantially harder but still tractable via Pontryagin spaces.

The numerical probe in `simulate_reconstruction.py` is the first step
toward answering this question.
