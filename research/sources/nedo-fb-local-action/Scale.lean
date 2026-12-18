import Std
open Lean.Grind
namespace LocalAction
variable {K : Type} [Field K]

-- Eq. (6) of Castera & Ochs, expressed entrywise in terms of
-- y divided by the scalar product of y and the gradient change.
def update (ri rj zi zj gamma : K) := ri*zj + rj*zi - gamma*zi*zj
theorem scale_null (ri rj yi yj gamma c t t' : K) (h : c*t' = t) :
    update ri rj ((c*yi)*t') ((c*yj)*t') gamma =
      update ri rj (yi*t) (yj*t) gamma := by
  have hi : c*yi*t'=yi*t := by grind
  have hj : c*yj*t'=yj*t := by grind
  rw [hi,hj]

-- x' = L x, E'(x') = M E(x'/L). li and mi are reciprocal unit changes.
-- p_i = g_i / k_i and y_i/k_i have length units. s_i has them already.
theorem length_transform (g ik L M li mi : K) (hl : L*li = 1) (hm : M*mi = 1) :
    (M*li*g)*(L*L*mi*ik) = L*(g*ik) := by
  have h : M*li*L*L*mi = L*(M*mi)*(L*li) := by grind
  have h' : M*li*L*L*mi = L := by grind
  grind

theorem ratio_transform (g ik M mi : K) (hm : M*mi = 1) :
    (M*g)*(mi*ik) = g*ik := by grind

def readout (ref a u : K) := ref+a*u
theorem action (ref a u L : K) :
    readout (L*ref) (L*a) u = L*readout ref a u := by
  unfold readout
  grind

-- At a fixed observation with nonzero local unit a there is no compensating
-- output-coordinate freedom. This does not assert unique network parameters.
theorem identified (ref a u v : K) (ha : a ≠ 0)
    (h : readout ref a u = readout ref a v) : u = v := by
  unfold readout at h
  have hz : a*(u-v)=0 := by grind
  have hv := Field.mul_inv_cancel ha
  have he : (a*a⁻¹)*(u-v)=a⁻¹*(a*(u-v)) := by grind
  grind

-- In a strictly curved direction, deviations from stationarity cost energy.
-- Relative to the frozen quadratic only, not the full SOC term.
variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
theorem action_gap (a k u v : K) (hk : 0 < k) (ha : a ≠ 0) (hne : u ≠ v) :
    0 < k*a^2*(u-v)^2 := by
  exact OrderedRing.mul_pos (OrderedRing.mul_pos hk (OrderedRing.sq_pos ha))
    (OrderedRing.sq_pos (show u-v ≠ 0 by grind))
end LocalAction
#print axioms LocalAction.scale_null
#print axioms LocalAction.length_transform
#print axioms LocalAction.ratio_transform
#print axioms LocalAction.action
#print axioms LocalAction.identified
#print axioms LocalAction.action_gap
