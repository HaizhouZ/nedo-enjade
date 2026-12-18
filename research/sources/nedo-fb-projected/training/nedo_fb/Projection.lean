import Std
open Lean.Grind

namespace ProjectedStep
variable {K : Type} [Field K]

-- g = pᵀ∇E, m = pᵀDp, d = a p. m ≠ 0 for nonzero p and positive masses.
def coeff (g m b : K) := -b*g/m

theorem projected (g m b : K) (hm : m ≠ 0) :
    g + m * coeff g m b = (1-b)*g := by
  unfold coeff
  grind

theorem rescale (g m b c x : K) (hm : m ≠ 0) (hc : c ≠ 0) :
    coeff (c*g) (c*c*m) b * (c*x) = coeff g m b * x := by
  have hh : c*c*m ≠ 0 := by grind
  have h := projected (c*g) (c*c*m) b hh
  have h' := projected g m b hm
  grind

theorem response (g m b t : K) (hm : m ≠ 0) :
    coeff (t*g) m b = t * coeff g m b := by
  have h := projected (t*g) m b hm
  have h' := projected g m b hm
  grind

-- Fixed p and a nonzero slope identify b. Does not identify network weights.
theorem fraction (g m b z : K) (hm : m ≠ 0) (hg : g ≠ 0)
    (he : coeff g m b = coeff g m z) : b = z := by
  have h := projected g m b hm
  have h' := projected g m z hm
  grind

-- r is directional change in actual trial gradient, divided by the inertial change.
theorem actual (g m b r : K) (hm : m ≠ 0) :
    g + r*m*coeff g m b = (1-r*b)*g := by
  have h := projected g m b hm
  grind
end ProjectedStep
