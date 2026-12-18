import L2O
import Rank
open Lean.Grind
namespace Neural
set_option maxHeartbeats 1300000
variable {K : Type} [Field K]

-- Exact zero policy. No division by a fixed epsilon.
def ratio [DecidableEq K] (x m : K) := if m=0 then 0 else x/m

theorem scale_features [DecidableEq K] (x t a : K) (ha : a≠0) :
    ratio (a*x) (a*t)=ratio x t := by
  unfold ratio
  by_cases hz : t=0
  · simp [hz,Semiring.mul_zero]
  have h : a*t≠0 := by grind
  rw [if_neg h, if_neg hz,Field.div_eq_mul_inv,Field.div_eq_mul_inv]
  have := Field.mul_inv_cancel hz
  have := Field.mul_inv_cancel h
  grind

-- Any fixed scalar/vector message network of the normalized packet.
theorem homogeneous [DecidableEq K] {I : Type} (x : I → K)
    (f : (I → K) → K) (r t a : K) (ha : a≠0) :
    (a*r)*f (fun i => ratio (a*x i) (a*t)) =
    a*(r*f (fun i => ratio (x i) t)) := by
  have h : (fun i => ratio (a*x i) (a*t))=(fun i => ratio (x i) t) :=
    funext fun i => scale_features _ _ _ ha
  rw [h];grind

theorem at_rest (u f : K) : u*0*f=0 := by grind

-- Pure unit transport, not a preconditioner or a numerical inverse.
theorem units (g q d f l u t : K) (hf : f≠0) (hl : l≠0)
    (hu : u≠0) (ht : t≠0) :
    (u*g)/(u*f)=g/f ∧ (t*d)/(t*l)=d/l ∧
    (u*q/t)*(t*l)/(u*f)=q*l/f := by
  have := Field.mul_inv_cancel hf
  have := Field.mul_inv_cancel hl
  have := Field.mul_inv_cancel ht
  have := Field.mul_inv_cancel (show u*f≠0 by grind)
  have := Field.mul_inv_cancel (show t*l≠0 by grind)
  simp only [Field.div_eq_mul_inv]
  grind

-- Fusing the vector lift after scalar activations changes no learned map.
theorem reorder (a b v w x y m n : K) :
    a*(v*x+w*y)+b*(m*x+n*y)=(a*v+b*m)*x+(a*w+b*n)*y := by grind

-- Competing parameterizations that were screened out.
theorem scale_orbit (act : K → K) (w y c : K)
    (hc : c≠0) (hom : act (c*y)=c*act y) : (w/c)*act (c*y)=w*act y := by
  have := Field.mul_inv_cancel hc
  rw [hom,Field.div_eq_mul_inv];grind

theorem split_bias (a b t : K) : a+t+(b-t)=a+b := by grind

-- SiLU(x) = x/(1+exp(-x)). This identity isolates the possible
-- discrete sign change without equating it to continuous rescaling.
theorem silu_sign (x e : K) (he : e≠0) (h : 1+e≠0) :
    (-x)/(1+e) = x/(1+e⁻¹)-x := by
  have := Field.mul_inv_cancel he
  have := Field.mul_inv_cancel h
  have := Field.mul_inv_cancel (show 1+e⁻¹≠0 by grind)
  rw [Field.div_eq_mul_inv,Field.div_eq_mul_inv];grind

-- A sign-sensitive separation even when the mean neighbor vector vanishes.
-- A unit e1 center receives e1,-e1 or e2,-e2. The readout observes e1.
theorem signed_pair (p n : K) (h : n=p-1) : p-n=1 := by grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
-- At a zero center and cold history use one direct edge neuron whose
-- preactivation is alpha*(neighbor/max)^2 and whose lift reads the sender.
-- p=SiLU(alpha), q=SiLU(alpha/16), r=SiLU(4*alpha/25).
-- For alpha>0 sigmoid monotonicity gives r <= 4p/25.
theorem neighbors (p q r : K) (hp : 0 < p) (hq : 0 ≤ q)
    (hr : 25*r ≤ 4*p) : 4*r+5*p < q+8*p := by grind

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem old_alias (a : K) : 1*a+4*a+4*a=2*a+2*a+5*a := by grind

-- The positive max amplitude R never exceeds T. After multiplication by
-- R the normalized-input derivative is bounded even as T goes to zero.
theorem restore (r t normdiff dD dR M L out : K)
    (h : r ≤ t) (hn : 0 ≤ normdiff)
    (hm : 0 ≤ M) (hl : 0 ≤ L) (hd : dR ≤ dD)
    (rat : t*normdiff ≤ 2*dD) (tri : out ≤ M*dR + r*L*normdiff) :
    out ≤ (M+2*L)*dD := by
  have := OrderedRing.mul_nonneg (show 0 ≤ dD-dR by grind) hm
  have := OrderedRing.mul_nonneg (show 0 ≤ t-r by grind) hn
  have := OrderedRing.mul_nonneg (show 0 ≤ 2*dD-r*normdiff by grind) hl
  grind

-- Actual parameter derivative: for activation and lift variations u,v.
-- A scalar component per channel, then sum over channels and neighbors.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem product_increment (a v da dv : K) :
    (a+da)*(v+dv)-a*v=da*v+a*dv+da*dv := by grind

-- Width comparisons count the dense multiply-adds only.
theorem count : (384*296:Nat) = 113664 ∧ (384*296:Nat)>113574 ∧
    (19*384+384*296+26*296:Nat)=128656 := by decide
theorem cost (d v e : K) (large : 1 ≤ d)
    (lowE : 14312 ≤ e) (lowSum : 113664+14312 ≤ v+e) :
    113664+d*14312 ≤ v+d*e := by
  have := OrderedRing.mul_nonneg (show 0 ≤ d-1 by grind) (show 0 ≤ e-14312 by grind)
  grind
end Neural
#print axioms Neural.scale_features
#print axioms Neural.homogeneous
#print axioms Neural.units
#print axioms Neural.scale_orbit
#print axioms Neural.silu_sign
#print axioms Neural.neighbors
#print axioms Neural.restore
#print axioms Neural.cost
