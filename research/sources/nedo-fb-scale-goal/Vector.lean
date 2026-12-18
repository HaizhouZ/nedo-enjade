import Std
open Lean.Grind
namespace VectorReadout
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]

-- One vector readout has six signed weights. The representation T preserves
-- sums and scalar products by a coefficient. The gate network sees invariant
-- scalars, so the coefficients in the two frames coincide.
variable {V : Type} [Add V] [SMul K V]
def combine (a b c d e f : K) (u v w x y z : V) : V :=
  a • u + b • v + c • w + d • x + e • y + f • z

omit [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem equivariant (T : V → V)
    (add : ∀ u v, T (u+v) = T u + T v)
    (smul : ∀ (a : K) v, T (a • v) = a • T v)
    (a b c d e f : K) (u v w x y z : V) :
    T (combine a b c d e f u v w x y z) =
    combine a b c d e f (T u) (T v) (T w) (T x) (T y) (T z) := by
  simp only [combine,add,smul]

-- Nonnegative lengths are retained through any injective scalar encoder.
-- The magnitude provided to the gates distinguishes different positive multiples.
theorem visible_amplitude (enc : K → K)
    (inj : ∀ x y, enc x = enc y → x = y)
    (l r : K) (hl : 0 < l) (hr : r ≠ 1) : enc (r*l) ≠ enc l := by
  intro h
  have he := inj _ _ h
  have hpos := OrderedRing.mul_pos (OrderedRing.sq_pos (show r-1 ≠ 0 by grind)) hl
  have heq : (r-1)^2*l = 0 := by grind
  grind

-- Two vertices in 2D, Hessian [[2I,I],[I,2I]], g1=(1,0), g2=(0,1).
-- X = three times the displacement, so integer arithmetic suffices.
def balanced (x y z w : Int) : Prop :=
  2*x+z = -3 ∧ 2*y+w = 0 ∧ x+2*z = 0 ∧ y+2*w = -3
theorem new_direction :
    (¬ ∃ a b, balanced a 0 0 b) ∧ balanced (-2) 1 1 (-2) := by
  unfold balanced
  omega

-- Exact ambiguity even for one scalar DOF: m=1, spring=1, same current
-- gradient=1 and empty history. dt=1 gives 2, dt=1/2 gives 5.
theorem blind_dt (d : K) : ¬ (2*d + 1 = 0 ∧ 5*d + 1 = 0) := by
  grind

-- Same dt, same action on every observed displacement (x,0), distinct
-- optimal next actions. Metadata can only resolve the cases it distinguishes.
def force (a x y : K) : K × K := (2+2*x+y,2+x+a*y)
theorem hidden (a b : K) (h : a ≠ b) :
    (∀ x : K, force a x 0 = force b x 0) ∧
    ¬ ∃ u v : K, force a (u-1) v = (0,0) ∧ force b (u-1) v = (0,0) := by
  simp only [force, Prod.mk.injEq]
  constructor
  · intro x; grind
  · rintro ⟨u,v,h1,h2⟩
    have hn : v ≠ 0 := by grind
    have he : (a-b)*v = 0 := by grind
    have hp := OrderedRing.mul_pos (OrderedRing.sq_pos (show a-b ≠ 0 by grind)) (OrderedRing.sq_pos hn)
    have : (a-b)^2*v^2 = 0 := by grind
    grind
end VectorReadout
#print axioms VectorReadout.equivariant
#print axioms VectorReadout.visible_amplitude
#print axioms VectorReadout.new_direction
#print axioms VectorReadout.blind_dt
#print axioms VectorReadout.hidden
