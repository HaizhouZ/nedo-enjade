import Std

/- Lean 4.25.0, no Mathlib. Algebra over an arbitrary linearly ordered field.
   These are structural theorems, not a verification of floating-point kernels.
   Q2 denotes twice the quadratic change, with directional derivative l
   and positive directional curvature k. -/
open Lean.Grind
namespace Nedo
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
         [Std.IsLinearOrder K] [OrderedRing K]

def Q2 (k l t : K) := k*t^2 + 2*l*t

-- Rescaling a search vector and inversely rescaling its coefficient
-- leaves the line-search objective unchanged.
theorem rescale (k l t a c : K) (ht : t = a*c) :
    Q2 (a^2*k) (a*l) c = Q2 k l t := by
  unfold Q2
  grind

-- Even a unit-alpha penalty cannot identify the component parallel to v.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem shear (u v a b c : K) :
    a*(u+c*v) + (b-a*c)*v = a*u + b*v := by grind

theorem direct_gap (k l t : K) (hk : 0 < k) (h : k*t+l = 0)
    (ne : t ≠ 1) :
    Q2 k l 1 - Q2 k l t = k*(1-t)^2 ∧ Q2 k l t < Q2 k l 1 := by
  have hp := OrderedRing.mul_pos hk (OrderedRing.sq_pos (show 1-t ≠ 0 by grind))
  unfold Q2
  grind

-- Proposals are evaluated at t=1. Descent slope alone is insufficient.
theorem full_step (k l : K) : Q2 k l 1 < 0 ↔ k < -(2*l) := by
  unfold Q2
  grind

-- Two coupled SPD matrices with the same first column. Their energies are
-- represented by 2*(2x²+2xy+a*y²) = (2x+y)^2 + (2a-1)*y².
theorem positive_coupled (x y a : K) (ha : 0 < 2*a-1) (hxy : x ≠ 0 ∨ y ≠ 0) :
    0 < 2*(2*x^2+2*x*y+a*y^2) := by
  have h0 : 0 ≤ (2*x+y)^2 := OrderedRing.sq_nonneg
  by_cases h : y = 0
  · subst y
    have hx := OrderedRing.sq_pos (show x ≠ 0 by grind)
    grind
  · have hn := OrderedRing.mul_pos ha (OrderedRing.sq_pos h)
    grind

-- The same initial gradient (2,2) and accumulated displacement (-1,0)
-- produce (0,1) for every a. No fixed next step solves both systems.
def force (a x y : K) : K × K := (2 + 2*x + y, 2 + x + a*y)
theorem indistinguishable (a b : K) (hab : a ≠ b) :
    (∀ x : K, force a x 0 = force b x 0) ∧
    ¬ ∃ u v : K, force a (u-1) v = (0,0) ∧ force b (u-1) v = (0,0) := by
  simp only [force, Prod.mk.injEq]
  constructor
  · intro x; grind
  · rintro ⟨u,v,h1,h2⟩
    have hn : v ≠ 0 := by grind
    have hzero : (a-b)*v = 0 := by grind
    have ha : a-b ≠ 0 := by grind
    have hm := OrderedRing.mul_pos (OrderedRing.sq_pos ha) (OrderedRing.sq_pos hn)
    have : (a-b)^2*v^2 = 0 := by grind
    grind

-- Local work preserved by reciprocal diagonal transformations.
theorem work (p pinv s y : K) (h : p*pinv = 1) :
    (pinv*s)*(p*y) = s*y := by grind

-- Frozen signs: P positive diagonal, W diagonal, T symmetric. For any fixed
-- gains put L = diag(a) P and R = diag(c) T W P. The direction is
-- -(Lᵀ L g + Rᵀ R g + eps Pᵀ P g). Inner products are over arbitrary V.
structure Pairing (V K : Type) [Field K] [LE K] [LT K] [Add V] [Neg V] [SMul K V] where
  dot : V → V → K
  dot_add : ∀ g x y, dot g (x+y) = dot g x + dot g y
  dot_neg : ∀ g x, dot g (-x) = -dot g x
  dot_scale : ∀ g x (r : K), dot g (r • x) = r * dot g x
  nn : ∀ x, 0 ≤ dot x x

theorem learned_descent {V : Type} [Add V] [Neg V] [SMul K V]
    (d : Pairing V K) (L R P Lt Rt Pt : V → V) (g : V) (eps : K)
    (adjL : ∀ x y, d.dot x (Lt y) = d.dot (L x) y)
    (adjR : ∀ x y, d.dot x (Rt y) = d.dot (R x) y)
    (adjP : ∀ x y, d.dot x (Pt y) = d.dot (P x) y)
    (nz : 0 < d.dot (P g) (P g)) (pos : 0 < eps) :
    d.dot g (-(Lt (L g) + Rt (R g) + eps • Pt (P g))) < 0 := by
  rw [d.dot_neg, d.dot_add, d.dot_add, d.dot_scale, adjL, adjR, adjP]
  have h1 := d.nn (L g)
  have h2 := d.nn (R g)
  have h3 := OrderedRing.mul_pos pos nz
  grind

end Nedo
#print axioms Nedo.learned_descent
#print axioms Nedo.indistinguishable
#print axioms Nedo.direct_gap

namespace Nedo
open Lean.Grind
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
         [Std.IsLinearOrder K] [OrderedRing K]

-- The deployed local variant uses d_j = -(a²+eps) p² g_j.
-- One shared p and a for all three coordinates of a vertex.
theorem local_work (a eps p x y z : K)
    (he : 0 < eps) (hp : 0 < p) (hn : 0 < x^2+y^2+z^2) :
    let step := fun g => -(a^2+eps)*p*p*g
    x * step x + y * step y + z * step z < 0 := by
  have ha : 0 ≤ a^2 := OrderedRing.sq_nonneg
  have h := OrderedRing.mul_pos (OrderedRing.mul_pos
    (show 0 < a^2+eps by grind) (OrderedRing.mul_pos hp hp)) hn
  have hid : x * (-(a^2+eps)*p*p*x) + y * (-(a^2+eps)*p*p*y) +
      z * (-(a^2+eps)*p*p*z) = -((a^2+eps)*(p*p)*(x^2+y^2+z^2)) := by grind
  dsimp
  grind

-- Coherent positive changes of force and length units. Stiffness scales
-- by k, length by t, and force by k*t. Cube-root term in D is defined
-- by extra^3 * edgeLengthSq = membrane * squaredForce.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem extra_scaling (extra edgeLengthSq membrane squaredForce k t : K)
    (h : extra^3*edgeLengthSq = membrane*squaredForce) :
    (k*extra)^3*(t^2*edgeLengthSq) = (k*membrane)*((k*t)^2*squaredForce) := by
  grind

-- The linear relation D d = -gain*g is unchanged after this scaling.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem output_scaling (D d gain g k t : K) (h : D*d = -gain*g) :
    k*D*(t*d) = -gain*(k*t*g) := by grind

-- A strictly convex two-site example with negative local s_i y_i.
theorem negative_local : let x : Int := 1; let y : Int := 2
                         let a : Int := 3; let b : Int := -2
                         x*(a*x+b*y) < 0 ∧ 0 < x*(a*x+b*y)+y*(b*x+a*y) := by decide
end Nedo
#print axioms Nedo.local_work
#print axioms Nedo.extra_scaling
#print axioms Nedo.output_scaling

#print axioms Nedo.negative_local
