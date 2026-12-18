import Std
open Lean.Grind
namespace Completion
variable {R : Type} [Field R]

-- One coordinate of H v = u + s(a - <y,u>/sigma), u = M (v - a y).
-- rho is the reciprocal of sigma. The first theorem uses only linearity at 0.
def action (u s a rho yu : R) := u + s*(a-rho*yu)
theorem secant (s sigma rho : R) (h : sigma*rho = 1)
    (Mcoord My : R → R) (h0 : Mcoord 0 = 0) (h1 : My 0 = 0) :
    action (Mcoord (1-sigma*rho)) s (sigma*rho) rho (My (1-sigma*rho)) = s := by
  have hz : 1-sigma*rho = 0 := by grind
  rw [hz,h0,h1,h]
  unfold action
  grind

-- Pair with v, using <s,v>=sigma*a. The first term is
-- <v-a*y, M(v-a*y)> and the second is a^2 sigma.
theorem quadratic (sigma rho sv vu yu a : R) (h : sigma*rho = 1)
    (ha : sv = sigma*a) :
    action vu sv a rho yu = (vu-a*yu)+sigma*a^2 := by
  unfold action
  have hb : sigma*rho*a*yu=a*yu := by rw [h]; grind
  grind

-- Difference of two symmetric direct operators satisfying B*s=y.
-- In P*C*P, the row and column contractions with s are zero.
theorem correction (c si sj inv left right both : R)
    (hl : left=0) (hr : right=0) (hb : both=0) :
    c - si*inv*left - right*inv*sj + si*inv*both*inv*sj = c := by grind

-- Damping the complement does not change the observed secant.
-- alpha=(s^T y)^2/((s^T K s)(y^T K^-1 y)), times the squared
-- norm of the oblique projection (in K units).
theorem cancellation (sy ss yy invprod invsy : R)
    (hs : ss*yy*invprod=1) (hc : sy*invsy=1) :
    (sy^2*invprod)*(ss*yy*invsy^2)=1 := by
  have h : (sy^2*invprod)*(ss*yy*invsy^2) =
      (ss*yy*invprod)*(sy*invsy)^2 := by grind
  rw [h, hs, hc]
  grind
end Completion
#print axioms Completion.secant
#print axioms Completion.quadratic
#print axioms Completion.correction
#print axioms Completion.cancellation
