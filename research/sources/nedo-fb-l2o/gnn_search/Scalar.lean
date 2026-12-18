import L2O
open Lean.Grind
namespace Scalar
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]
set_option maxHeartbeats 1500000
theorem nn (a : K) : 0 ≤ a^2 := OrderedRing.sq_nonneg

-- A sharper current Lipschitz estimate which suffices even when replacing the
-- operator norm by the Frobenius norm. No calculus or numerical optimization.
theorem radial (a b r : K) (ha : 0 ≤ a) (hb : 0 ≤ b) (_hr : 0 ≤ r) :
    3*r^3*(a+b) ≤ 2*((a^2+r^2)*(b^2+r^2)) := by
  let s := a+b
  by_cases h : 3*r ≤ 2*s
  · have ht := OrderedRing.mul_nonneg
      (OrderedRing.mul_nonneg (nn r) (show 0 ≤ s by unfold s; grind))
      (show 0 ≤ 2*s-3*r by grind)
    have := nn (a*b-r^2)
    unfold s at ht
    grind
  · have h1 := OrderedRing.mul_nonneg (show 0 ≤ 3*r-2*s by grind)
      (show 0 ≤ 3*r+2*s by unfold s at *; grind)
    have h2 := nn (a-b)
    have h3 := nn r
    have lo : 0 ≤ 8*r^2-4*a*b-s^2 := by unfold s at *; grind
    have h4 := OrderedRing.mul_nonneg h2 lo
    have h5 := nn ((s-r)*(s+r))
    have h6 := nn ((s-r)*r)
    have h7 := nn (r*(4*s-5*r))
    have h8 := nn (r^2)
    have eq : 16*(2*((a^2+r^2)*(b^2+r^2))-3*r^3*(a+b)) =
        2*(a-b)^2*(8*r^2-4*a*b-s^2) + 2*((s-r)*(s+r))^2 +
        4*((s-r)*r)^2 + (r*(4*s-5*r))^2 + (r^2)^2 := by unfold s; grind
    grind

theorem bound (a b r Z : K) (ha : 0 ≤ a) (hb : 0 ≤ b) (hr : 0 ≤ r) (hz : Z ≤ a*b) :
    let D := (a^2+r^2)*(b^2+r^2)
    r^2*(9*(r^2)^2*(a^2-b^2)^2+2*D*(a^2*b^2-Z^2)) ≤
       4*D^2*(a^2+b^2-2*Z) := by
  let D := (a^2+r^2)*(b^2+r^2)
  have hp : 0 ≤ D := OrderedRing.mul_nonneg
    (show 0 ≤ a^2+r^2 by have := nn a;have := nn r;grind)
    (show 0 ≤ b^2+r^2 by have := nn b;have := nn r;grind)
  have hd : 0 ≤ 4*D-r^2*(a*b+Z) := by
    have := OrderedRing.mul_nonneg (nn r) (show 0 ≤ a*b-Z by grind)
    have := nn (a*b)
    have := nn (r*(a-b))
    have := nn (r*a)
    have := nn (r*b)
    have := nn (r^2)
    unfold D
    grind
  have hlo := radial a b r ha hb hr
  have hrad := OrderedRing.mul_nonneg (nn (a-b))
    (OrderedRing.mul_nonneg (show 0 ≤ 2*D-3*r^3*(a+b) by unfold D;grind)
      (show 0 ≤ 2*D+3*r^3*(a+b) by
        have := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg (nn r) hr) (show 0 ≤ a+b by grind)
        grind))
  have hang := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hp (show 0 ≤ a*b-Z by grind)) hd
  change r^2*(9*(r^2)^2*(a^2-b^2)^2+2*D*(a^2*b^2-Z^2)) ≤ 4*D^2*(a^2+b^2-2*Z)
  grind

-- Take X=||Δx||², Y=||Δy||², U=dot(Δx,Δy). No direction test
-- enters the inference. The disk bound and squares imply both sides.
theorem response (X Y U : K)
    (disk : 576*Y-96*U+4*X ≤ X)
    (lo : 0 ≤ X-48*U+576*Y)
    (hi : 0 ≤ X-16*U+64*Y) :
    X ≤ 576*Y ∧ 64*Y ≤ X ∧ X ≤ 24*U ∧ 8*Y ≤ U := by
  grind

theorem original_merit (Y U curvature C0 C1 L beta : K)
    (work : 8*Y ≤ U) (upper : curvature ≤ L*Y) (soc : 2*(C1-C0) ≤ beta*Y) :
    L2O.twiceMerit U curvature C1 - L2O.twiceMerit 0 0 C0 ≤
      (L+beta-16)*Y := by
  unfold L2O.twiceMerit
  have h : (L+beta-16)*Y=L*Y+beta*Y-16*Y := by grind
  grind

-- Constrained optimum, measured full-action curvature gap and excitation.
theorem growth (delta2 step2 Q C dsoc linear curv m beta : K)
    (variational : 0 ≤ linear+dsoc)
    (excite : delta2 ≤ 2048*step2)
    (lower : m*step2 ≤ curv) (bend : -beta*step2 ≤ 2*(C-dsoc))
    (positive : beta < m) (qdef : 2*Q=2*linear+curv) :
    (m-beta)*delta2 ≤ 4096*(Q+C) := by
  have := OrderedRing.mul_nonneg (show 0 ≤ m-beta by grind)
    (show 0 ≤ 2048*step2-delta2 by grind)
  grind
end Scalar
#print axioms Scalar.bound
#print axioms Scalar.response
#print axioms Scalar.original_merit
#print axioms Scalar.growth
