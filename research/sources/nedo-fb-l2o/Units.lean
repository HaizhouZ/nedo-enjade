import Std
open Lean.Grind

namespace Observed
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K] [DecidableLT K]

-- Unit conversion multiplies B by e, C by f and the local compliance
-- limit by u. For energy e, length l one has f=(e/l)^2, u=l^2/e.
-- The relation f*u=e accounts for both the fitted and prior branches.
def response (b c cap : K) :=
  if 0 < b ∧ 0 < c then
    if b/c < cap then b/c else cap
  else cap

theorem pos_scaled (m x : K) (hm : 0 < m) : 0 < m*x ↔ 0 < x := by
  constructor
  · intro h
    by_cases hx : 0 < x
    · exact hx
    have hp := OrderedRing.mul_nonneg (show 0 ≤ m by grind) (show 0 ≤ -x by grind)
    have he : m*(-x) = -(m*x) := by grind
    grind
  · exact OrderedRing.mul_pos hm

theorem lt_scaled (m x y : K) (hm : 0 < m) : m*x < m*y ↔ x < y := by
  have hh := pos_scaled m (y-x) hm
  have he : m*(y-x) = m*y-m*x := by grind
  grind

theorem guarded_scaling (b c cap e f u : K)
    (he : 0 < e) (hf : 0 < f) (hu : 0 < u) (units : f*u=e) :
    response (e*b) (f*c) (u*cap) = u*response b c cap := by
  unfold response
  simp only [pos_scaled e b he, pos_scaled f c hf]
  by_cases h : 0 < b ∧ 0 < c
  · rw [if_pos h, if_pos h]
    have hc := OrderedRing.mul_pos hf h.2
    have h1 := Field.mul_inv_cancel (show f*c ≠ 0 by grind)
    have h2 := Field.mul_inv_cancel (show c ≠ 0 by grind)
    have hx : (f*c)*(u*(b/c))=(f*u)*b*(c*c⁻¹) := by grind
    have hd : (e*b)/(f*c) = u*(b/c) := by
      have hid : (e*b)/(f*c)=((f*c)*(u*(b/c)))*(f*c)⁻¹ := by grind
      have fac : ((f*c)*(u*(b/c)))*(f*c)⁻¹ = ((f*c)*(f*c)⁻¹)*(u*(b/c)) := by grind
      rw [hid,fac,h1]
      grind
    simp only [hd, lt_scaled u (b/c) cap hu]
    split <;> rfl
  · rw [if_neg h, if_neg h]

end Observed
#print axioms Observed.guarded_scaling
