import Expressive
open Lean.Grind Frobenius
namespace Amplitude
set_option maxHeartbeats 1600000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]

-- The witness is finite. Holding the direct coefficient fixed, every
-- change of either measured output by at most eps needs table changes
-- of size at most 21*eps, independently at all spatial knots.
theorem finite_radius (a b x y g m eps : K)
    (he : 0 ≤ eps) (hg : 1 ≤ 20*g) (hm : m^2 ≤ 1)
    (hx : -eps ≤ x ∧ x ≤ eps) (hy : -eps ≤ y ∧ y ≤ eps)
    (u : x=a+m*b) (v : y=g*b) :
    (-21*eps ≤ a ∧ a ≤ 21*eps) ∧ (-21*eps ≤ b ∧ b ≤ 21*eps) := by
  have mb : -1 ≤ m ∧ m ≤ 1 := by
    have h1 := Geometry.nn (m-1)
    have h2 := Geometry.nn (m+1)
    grind
  have bb : -20*eps ≤ b ∧ b ≤ 20*eps := by
    by_cases hb : 0 ≤ b
    · have := OrderedRing.mul_nonneg (show 0 ≤ 20*g-1 by grind) hb
      grind
    · have := OrderedRing.mul_nonneg (show 0 ≤ 20*g-1 by grind) (show 0 ≤ -b by grind)
      grind
  by_cases hb : 0 ≤ b
  · have := OrderedRing.mul_nonneg (show 0 ≤ 1-m by grind) hb
    have := OrderedRing.mul_nonneg (show 0 ≤ 1+m by grind) hb
    grind
  · have := OrderedRing.mul_nonneg (show 0 ≤ 1-m by grind) (show 0 ≤ -b by grind)
    have := OrderedRing.mul_nonneg (show 0 ≤ 1+m by grind) (show 0 ≤ -b by grind)
    grind

-- Directly stored coefficients. The admissible sets shrink with
-- the skip coefficient, without a second, compensating learned factor.
theorem adjacent (n den eps c a b : K) (hn : 0 < n) (hd : 0 < den)
    (hr : 168*n*den*eps ≤ c)
    (ha : -21*eps ≤ a ∧ a ≤ 21*eps) (hb : -21*eps ≤ b ∧ b ≤ 21*eps) :
    -c ≤ 4*n*den*(a-b) ∧ 4*n*den*(a-b) ≤ c := by
  have hp := OrderedRing.mul_pos hn hd
  have := OrderedRing.mul_nonneg (show 0 ≤ n*den by grind) (show 0 ≤ 42*eps-a+b by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ n*den by grind) (show 0 ≤ 42*eps+a-b by grind)
  grind

-- All three vertices have the same present force and the same history.
-- Averaging leaves the history unchanged for every routing in the search.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem routes (w l r : K) : (1-w)*l+w*l=l ∧ (1-w)*r+w*r=r := by grind

theorem uniform (r s p a b c d : K) :
    let y := Observable.node Observable.e1 Observable.e1
        (Observable.e2 r) (Observable.e3 s) p a b c d
    y 0=1+p+a+b/4 ∧ y 1=Observable.gain r*c ∧ y 2=Observable.gain s*d := by
  obtain ⟨u,v⟩ := Observable.orthogonal r s
  dsimp only
  unfold Observable.node
  rw [u,v]
  have i := Field.mul_inv_cancel (show (2:K)≠0 by grind)
  have j := Field.mul_inv_cancel (show (4:K)≠0 by grind)
  have id : (4:K)⁻¹=(2:K)⁻¹*(2:K)⁻¹ := by
    calc
      _ = (4:K)⁻¹ * (2*2⁻¹)*(2*2⁻¹) := by rw [i];grind
      _ = _ := by grind
  simp [Observable.e1, Observable.e2, Observable.e3, fuse, sq, dot,
    Field.div_eq_mul_inv]
  all_goals grind

def twiceQ (d : K) := 4*d^2-2*d

-- Forced ascent for every legal parameter in the first family on a
-- contact-free curvature-4 example. This does not identify the curvature
-- of the production problem.
theorem forced_ascent (p a b d : K) (hp : -1 ≤ 4*p)
    (ha : -1 ≤ 32*a) (hb : -1 ≤ 32*b) (step : d=1+p+a+b/4) :
    91 ≤ 128*d ∧ 0 < twiceQ d ∧ 0 < 4*d-1 := by
  have e : 4*(b/4)=b := by
    have := Field.mul_inv_cancel (show (4:K)≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  have hd : 91 ≤ 128*d := by grind
  have := OrderedRing.mul_pos (show 0 < d by grind) (show 0 < 4*d-2 by grind)
  unfold twiceQ
  grind

theorem minimum (d : K) :
    4*(twiceQ d-twiceQ (1/4))=(4*d-1)^2 ∧ twiceQ ((1:K)/4)<0 := by
  have e := Field.mul_inv_cancel (show (4:K)≠0 by grind)
  have ea : 4*((4:K)⁻¹)^2=(4:K)⁻¹ := by rw [show 4*((4:K)⁻¹)^2=4*4⁻¹*4⁻¹ by grind,e]; grind
  unfold twiceQ
  simp only [Field.div_eq_mul_inv]
  grind

-- Use the same spatial and temporal estimates as Bounds.graph with the
-- coefficient constraints multiplied by c. Only the admissible set changes.
theorem altered (x neigh hist step residual c : K)
    (hc : 1 ≤ 4*c ∧ c ≤ 1) (contract : neigh ≤ x)
    (tri : 64*residual ≤ c*(8*x+4*hist+4*step+10*neigh+8*x)) :
    64*residual ≤ c*(26*x+4*hist+4*step) := by
  have := OrderedRing.mul_nonneg (show 0 ≤ c by grind) (show 0 ≤ x-neigh by grind)
  grind

theorem gain (x y residual c : K) (hc : 1 ≤ 4*c ∧ c ≤ 1) (hx : 0 ≤ x)
    (err : 64*residual ≤ 26*c*x) (rev : c*x ≤ y+residual) (tri : y ≤ c*x+residual) :
    19*x ≤ 128*y ∧ 32*y ≤ 45*x := by
  have := OrderedRing.mul_nonneg (show 0 ≤ 4*c-1 by grind) hx
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-c by grind) hx
  grind
end Amplitude
#print axioms Amplitude.finite_radius
#print axioms Amplitude.adjacent
#print axioms Amplitude.uniform
#print axioms Amplitude.routes
#print axioms Amplitude.forced_ascent
#print axioms Amplitude.minimum
#print axioms Amplitude.altered
#print axioms Amplitude.gain

namespace Amplitude
open Observable
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]
-- On the zero-mean triangle (e1,-e1,0), all nonzero spatial messages
-- at vertex 1 come from -e1. The edge from zero contributes nothing.
-- Oddness of simultaneous sign reversal gives the opposite message at
-- vertex 2 and exact cancellation at vertex 3.
theorem opposite (a b : K) :
    let v := Joint.neg (e1 : Vec K)
    (a * v 0 + b*fuse v e1 0)/2 = -a/2+b/8 := by
  have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
  have := Field.mul_inv_cancel (show (8:K) ≠ 0 by grind)
  have h : (8:K)⁻¹=2⁻¹*2⁻¹*2⁻¹ := by
    calc
      _ = (8:K)⁻¹ * (2*2⁻¹)*(2*2⁻¹)*(2*2⁻¹) := by grind
      _ = _ := by grind
  simp [Joint.neg,e1,fuse,sq,dot,Field.div_eq_mul_inv]
  all_goals grind

theorem triangle (c a b d : K) (hc : 3 ≤ 4*c)
    (ha : 32*a ≤ 1) (hb : -1 ≤ 32*b) (step : d=c-a/2+b/8) :
    187 ≤ 256*d ∧ 0 < twiceQ d ∧ 0 < 4*d-1 := by
  have h1 : 2*(a/2)=a := by
    have := Field.mul_inv_cancel (show (2:K)≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  have h2 : 8*(b/8)=b := by
    have := Field.mul_inv_cancel (show (8:K)≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  have hd : 187 ≤ 256*d := by grind
  have := OrderedRing.mul_pos (show 0 < d by grind) (show 0 < 4*d-2 by grind)
  unfold twiceQ
  grind

-- Losing an expressive range at the other end is a real trade-off.
theorem reverse_limit (c a b d : K) (hc : c ≤ 1)
    (ha : 32*a ≤ c) (hb : 32*b ≤ c) (step : d=c+a+b/4) :
    128*d ≤ 133 ∧ 4*d < 5 := by
  have h : 4*(b/4)=b := by
    have := Field.mul_inv_cancel (show (4:K)≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  grind
end Amplitude
#print axioms Amplitude.opposite
#print axioms Amplitude.triangle
#print axioms Amplitude.reverse_limit
namespace Amplitude
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]

-- The wider family uses l=min(1,c) as a constraint on the table domain.
-- Neither readout nor the learned tables are re-scaled at runtime.
theorem wider (x y residual c l : K) (hc : 1 ≤ 4*c ∧ 4*c ≤ 5)
    (hl : l ≤ c ∧ l ≤ 1) (hx : 0 ≤ x)
    (err : 64*residual ≤ 26*l*x) (rev : c*x ≤ y+residual) (tri : y ≤ c*x+residual) :
    19*x ≤ 128*y ∧ 32*y ≤ 53*x := by
  have := OrderedRing.mul_nonneg (show 0 ≤ 4*c-1 by grind) hx
  have := OrderedRing.mul_nonneg (show 0 ≤ 5-4*c by grind) hx
  have := OrderedRing.mul_nonneg (show 0 ≤ c-l by grind) hx
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-l by grind) hx
  grind

-- An unobserved scalar curvature still cannot be arbitrary.
theorem limit (c a b d : K) (hc : 1 ≤ 4*c)
    (ha : 32*a ≤ c) (hb : -c ≤ 32*b) (step : d=c-a/2+b/8) :
    251 ≤ 1024*d ∧ 0 < 9*d^2-2*d := by
  have h1 : 2*(a/2)=a := by
    have := Field.mul_inv_cancel (show (2:K)≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  have h2 : 8*(b/8)=b := by
    have := Field.mul_inv_cancel (show (8:K)≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  have hd : 251 ≤ 1024*d := by grind
  have := OrderedRing.mul_pos (show 0 < d by grind) (show 0 < 9*d-2 by grind)
  grind
end Amplitude
#print axioms Amplitude.wider
#print axioms Amplitude.limit
