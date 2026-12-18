import Geometry
import Memory
open Lean.Grind
namespace Bounds
set_option maxHeartbeats 1500000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]

-- r=C/D, D=|a|+|u|, C either |a-u| or |u|. Joint zero returns
-- zero by convention, so D*r=C still holds. Use the reverse triangle
-- inequalities |D-D'|, |C-C'| ≤ d = |Δa|+|Δu|. The message carries |a|.
theorem ratio (a D E C F r s d : K)
    (ha : 0 ≤ a) (hd : a ≤ D) (he : 0 ≤ s ∧ s ≤ 1)
    (h : D*r=C) (k : E*s=F)
    (hD : -d ≤ D-E ∧ D-E ≤ d) (hC : -d ≤ C-F ∧ C-F ≤ d) :
    -(2*d) ≤ a*(r-s) ∧ a*(r-s) ≤ 2*d := by
  have := OrderedRing.mul_nonneg he.1 (show 0 ≤ d-D+E by grind)
  have := OrderedRing.mul_nonneg he.1 (show 0 ≤ d+D-E by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-s by grind) (show 0 ≤ d by grind)
  by_cases hh : 0 ≤ r-s
  · have := OrderedRing.mul_nonneg (show 0 ≤ D-a by grind) hh
    have := OrderedRing.mul_nonneg ha hh
    grind
  · have := OrderedRing.mul_nonneg (show 0 ≤ D-a by grind) (show 0 ≤ s-r by grind)
    have := OrderedRing.mul_nonneg ha (show 0 ≤ s-r by grind)
    grind

-- Sharper estimate for t = U / (A+U). The coefficients t',1-t'
-- form a partition of unity. d is any simultaneous bound on |ΔU|,|ΔA|.
theorem fraction (A U B V r s d : K)
    (hA : 0 ≤ A) (hU : 0 ≤ U) (hs : 0 ≤ s ∧ s ≤ 1)
    (hr : (A+U)*r=U) (hk : (B+V)*s=V)
    (ha : -d ≤ A-B ∧ A-B ≤ d) (hu : -d ≤ U-V ∧ U-V ≤ d) :
    -d ≤ A*(r-s) ∧ A*(r-s) ≤ d := by
  have := OrderedRing.mul_nonneg hs.1 (show 0 ≤ d-A+B by grind)
  have := OrderedRing.mul_nonneg hs.1 (show 0 ≤ d+A-B by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-s by grind) (show 0 ≤ d-U+V by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-s by grind) (show 0 ≤ d+U-V by grind)
  by_cases hh : 0 ≤ r-s
  · have := OrderedRing.mul_nonneg hU hh
    have := OrderedRing.mul_nonneg hA hh
    grind
  · have := OrderedRing.mul_nonneg hU (show 0 ≤ s-r by grind)
    have := OrderedRing.mul_nonneg hA (show 0 ≤ s-r by grind)
    grind

-- The next three scalar lemmas combine Euclidean triangle bounds.
-- Each T is separately 1-Lipschitz by Certified.gate and Memory.past,
-- and |T(a,u)| ≤ |a| since T(0,u) = 0. Unit table slopes ≤ 1/64.
-- Edge contributions are measured in 64ths. The mean is over senders.
theorem edge (a u Z A0 A1 : K)
    (first : 64*A0 ≤ 2*a+3*(a+u))
    (second : 64*A1 ≤ 2*(a+u)+3*(a+u))
    (tri : Z ≤ A0+A1) : 64*Z ≤ 10*a+8*u := by grind

theorem localBound (x h s localErr p b c : K)
    (direct : 64*p ≤ 16*x)
    (first : 64*b ≤ 2*(x+h)+(x+h)+(x+s))
    (second : 64*c ≤ 2*(x+s)+(x+h)+(x+s))
    (tri : localErr ≤ p+b+c) : 64*localErr ≤ 24*x+4*h+4*s := by grind

-- Directed neighbor means have norm at most one in degree-weighted l2.
-- Jensen for a list of neighbor magnitudes, then each vertex occurs
-- degree times across receiver lists. Isolated vertices have zero mean.
def total (xs : List K) := xs.foldr (fun x y => x+y) 0
def number (xs : List K) := xs.foldr (fun _ y => (1:K)+y) 0

theorem deviations (xs : List K) (m : K) :
    0 ≤ total (xs.map (·^2))-2*m*total xs+number xs*m^2 := by
  induction xs with
  | nil => simp [total,number];grind
  | cons a xs ih =>
    have := Geometry.nn (a-m)
    simp only [total,number,List.map_cons,List.foldr_cons] at *
    grind
theorem jensen (xs : List K) (m : K) (h : number xs*m=total xs) :
    number xs*m^2 ≤ total (xs.map (·^2)) := by
  have hv := deviations xs m
  rw [←h] at hv
  grind

theorem graph (x neigh hist step residual : K)
    (contract : neigh ≤ x)
    (tri : 64*residual ≤ 24*x+4*hist+4*step+10*neigh+8*x) :
    64*residual ≤ 42*x+4*hist+4*step := by grind

theorem force (x y gap : K) (bound : 64*gap ≤ 42*x)
    (reverse : x ≤ y+gap) (forward : y ≤ x+gap) :
    11*x ≤ 32*y ∧ 32*y ≤ 53*x := by grind

theorem memory (past gap : K) (bound : 64*gap ≤ 4*past) :
    16*gap ≤ past := by grind

-- Incremental pairing in the same metric; squares of residuals and
-- of the input difference. No monotonicity of full SOC merit is assumed.
theorem work (X Y dot : K)
    (disk : 1024*(Y-2*dot+X) ≤ 441*X)
    (sq : 0 ≤ 1024*Y-704*dot+121*X) :
    11*X ≤ 32*dot := by grind

-- Bounded parameter variation for prescribed observations. A coefficient
-- change ≤ e changes a sender message by ≤2e|a| and local terms by ≤3e|x|.
theorem parameter (e X meanX delta : K) (he : 0 ≤ e)
    (contract : meanX ≤ X) (tri : delta ≤ 2*e*meanX+3*e*X) :
    delta ≤ 5*e*X := by
  have := OrderedRing.mul_nonneg he (show 0 ≤ X-meanX by grind)
  grind

end Bounds
#print axioms Bounds.ratio
#print axioms Bounds.fraction
#print axioms Bounds.jensen
#print axioms Bounds.force
#print axioms Bounds.work
#print axioms Bounds.parameter
