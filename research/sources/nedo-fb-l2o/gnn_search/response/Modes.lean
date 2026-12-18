import Geometry
open Lean.Grind
namespace Modes
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]
set_option maxHeartbeats 1500000

-- The coefficients of ONE symbolic witness are constants at the knots.
-- This lemma uses only the equations for the endpoint values. No new
-- loads, solver steps or inversions are evaluated by the GNN.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem chord (j k lo hi a : K) (hl : j*lo=1) (hh : (j+1)*hi=1)
    (ha : a=(j+1-k)*lo+(k-j)*hi) :
    j*(j+1)*(k*a-1)=(k-j)*(j+1-k) := by
  have e : j*(j+1)*a=(j+1-k)*(j+1)+(k-j)*j := by
    calc
      _ = (j+1-k)*(j+1)*(j*lo)+(k-j)*j*((j+1)*hi) := by rw [ha];grind
      _ = _ := by rw [hl,hh];grind
  rw [show j*(j+1)*(k*a-1)=k*(j*(j+1)*a)-j*(j+1) by grind, e]
  grind

theorem interpolation (j k lo hi a : K) (hj : 1 ≤ j)
    (lk : j ≤ k) (hk : k ≤ j+1) (hl : j*lo=1) (hh : (j+1)*hi=1)
    (ha : a=(j+1-k)*lo+(k-j)*hi) :
    0 ≤ k*a-1 ∧ 8*(k*a-1) ≤ 1 := by
  have h := chord j k lo hi a hl hh ha
  have u := OrderedRing.mul_nonneg (show 0 ≤ k-j by grind) (show 0 ≤ j+1-k by grind)
  have v := Geometry.nn (2*(k-j)-1)
  have g := OrderedRing.mul_nonneg (show 0 ≤ j-1 by grind) (show 0 ≤ j+2 by grind)
  have jp : 2 ≤ j*(j+1) := by grind
  constructor
  · by_cases y : 0 ≤ k*a-1
    · exact y
    · have := OrderedRing.mul_pos (show 0 < j*(j+1) by grind) (show 0 < 1-k*a by grind)
      grind
  · by_cases y : 8*(k*a-1) ≤ 1
    · exact y
    · have := OrderedRing.mul_pos (show 0 < j*(j+1) by grind) (show 0 < 8*(k*a-1)-1 by grind)
      grind

-- Same weights for every edge, step and material in the family:
-- A + g = a, B = 0, C = 1+a. F = kR only in this eigenmode test.
theorem blend (S F R k a u : K) (hs : 0 < S) (hr : 0 ≤ R) (hf : 0 ≤ F)
    (feedback : F=k*R) (mix : (S+F+R)*u=S*a+R*(1+a))
    (bound : 0 ≤ k*a-1 ∧ 8*(k*a-1) ≤ 1) :
    0 ≤ k*u-1 ∧ 8*(k*u-1) ≤ 1 := by
  have e : (S+F+R)*(k*u-1)=(S+R)*(k*a-1) := by
    rw [show (S+F+R)*(k*u-1)=k*((S+F+R)*u)-(S+F+R) by grind,mix]; grind
  have := OrderedRing.mul_nonneg (show 0 ≤ S+R by grind) bound.1
  have := OrderedRing.mul_nonneg (show 0 ≤ S+R by grind) (show 0 ≤ 1-8*(k*a-1) by grind)
  constructor
  · by_cases h : 0 ≤ k*u-1
    · exact h
    · have := OrderedRing.mul_pos (show 0 < S+F+R by grind) (show 0 < 1-k*u by grind); grind
  · by_cases h : 8*(k*u-1) ≤ 1
    · exact h
    · have := OrderedRing.mul_pos (show 0 < S+F+R by grind) (show 0 < 8*(k*u-1)-1 by grind); grind

theorem simultaneous (j k lo hi a S F R u : K)
    (hj : 1 ≤ j) (lk : j ≤ k) (hk : k ≤ j+1)
    (hl : j*lo=1) (hh : (j+1)*hi=1)
    (ha : a=(j+1-k)*lo+(k-j)*hi)
    (hs : 0 < S) (hr : 0 ≤ R) (hf : 0 ≤ F)
    (feedback : F=k*R) (mix : (S+F+R)*u=S*a+R*(1+a)) :
    64*(1-k*u)^2 ≤ 1 := by
  have b := blend S F R k a u hs hr hf feedback mix (interpolation j k lo hi a hj lk hk hl hh ha)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-8*(k*u-1) by grind)
    (show 0 ≤ 1+8*(k*u-1) by grind)
  grind

-- Interpretation: e holds the squared force or the energy gap for one
-- eigenmode. No claim here about arbitrary coupled SOC trajectories.
theorem trajectory (e factor : Nat → K) (step : ∀ i, e (i+1)=(factor i)^2*e i)
    (gain : ∀ i, 64*(factor i)^2 ≤ 1) (nn : ∀ i, 0 ≤ e i) (n : Nat) :
    (64:K)^n * e n ≤ e 0 := by
  induction n with
  | zero => rw [Semiring.pow_zero, Semiring.one_mul];grind
  | succ n ih =>
    have h : 64*e (n+1) ≤ e n := by
      rw [step]
      have := OrderedRing.mul_nonneg (show 0 ≤ 1-64*(factor n)^2 by have := gain n; grind) (nn n)
      grind
    have hp : 0 ≤ (64:K)^n := by
      clear h ih
      induction n with
      | zero => rw [Semiring.pow_zero];grind
      | succ i hi => rw [Semiring.pow_succ];exact OrderedRing.mul_nonneg hi (by grind)
    have := OrderedRing.mul_nonneg hp (show 0 ≤ e n-64*e (n+1) by grind)
    rw [Semiring.pow_succ];grind

-- No positive lower bound on the whole class. For any k>0, choosing
-- the same positive coefficient t in the three channels admits k*t=1.
theorem arbitrary (k : K) (hk : 0 < k) :
    ∃ t : K, 0 < t ∧ k*t=1 ∧ ∀ S F R : K, (S+F+R)*t=S*t+F*t+R*t := by
  have h := Field.mul_inv_cancel (show k ≠ 0 by grind)
  have hp : 0 < k⁻¹ := by
    by_cases y : 0 < k⁻¹
    · exact y
    · have := OrderedRing.mul_nonneg (show 0 ≤ k by grind) (show 0 ≤ -k⁻¹ by grind)
      grind
  exact ⟨k⁻¹,hp,h,by intros;grind⟩

-- Independent absolute-history test with fixed current force and material.
-- Same A=1,B=C=0. S>0 and larger F cause a strict response.
theorem reacts (S F G R u v : K) (hs : 0 < S) (hf : 0 ≤ F) (hr : 0 ≤ R)
    (hg : F < G) (hu : (S+F+R)*u=S) (hv : (S+G+R)*v=S) : v < u := by
  have pv : 0 < v := by
    by_cases h : 0 < v
    · exact h
    · have := OrderedRing.mul_nonneg (show 0 ≤ S+G+R by grind) (show 0 ≤ -v by grind)
      grind
  by_cases hx : v < u
  · exact hx
  have := OrderedRing.mul_pos (show 0 < G-F by grind) pv
  have := OrderedRing.mul_nonneg (show 0 ≤ S+F+R by grind) (show 0 ≤ v-u by grind)
  grind
end Modes
#print axioms Modes.simultaneous
#print axioms Modes.trajectory
#print axioms Modes.arbitrary
#print axioms Modes.reacts
