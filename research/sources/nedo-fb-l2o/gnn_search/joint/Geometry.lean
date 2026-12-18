import Observable
open Lean.Grind
namespace Geometry
set_option maxHeartbeats 2000000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem nn (v : K) : 0 ≤ v^2 := OrderedRing.sq_nonneg

-- Pick sender a=e1. Receiver u=(c,v,0), |u|=r. t=r/(1+r) gives
-- r in [1/2,2]. z=|a-u|/(1+r) ranges independently in [1/2,3/4].
theorem patch (r z c : K) (hr : 1 ≤ 2*r) (Hr : r ≤ 2) (hz : 1 ≤ 2*z) (Hz : 4*z ≤ 3)
    (cosine : 2*c=1+r^2-z^2*(1+r)^2) :
    1 ≤ 16*(r^2-c^2) := by
  have factor : 4*(r^2-c^2) =
      (1+r)^2*(1-z^2)*(z^2*(1+r)^2-(1-r)^2) := by
    have h : 4*c^2=(1+r^2-z^2*(1+r)^2)^2 := by
      calc
       _ = (2*c)^2 := by grind
       _ = _ := by rw [cosine]
    grind
  have s1 := OrderedRing.mul_nonneg (show 0 ≤ 2*r-1 by grind) (show 0 ≤ 2*r+5 by grind)
  have s2 := OrderedRing.mul_nonneg (show 0 ≤ 3-4*z by grind) (show 0 ≤ 3+4*z by grind)
  have s3 := OrderedRing.mul_nonneg (show 0 ≤ 2*z-1 by grind) (show 0 ≤ 2*z+1 by grind)
  have s4 := OrderedRing.mul_nonneg (show 0 ≤ 2*r-1 by grind) (show 0 ≤ 2-r by grind)
  have s5 := OrderedRing.mul_nonneg s3 (nn (1+r))
  have t : 5 ≤ 16*(z^2*(1+r)^2-(1-r)^2) := by grind
  have left : 63 ≤ 64*((1+r)^2*(1-z^2)) := by
    have := OrderedRing.mul_nonneg s1 (show 0 ≤ 1-z^2 by grind)
    grind
  have := OrderedRing.mul_nonneg (show 0 ≤ 64*((1+r)^2*(1-z^2))-63 by grind)
     (show 0 ≤ z^2*(1+r)^2-(1-r)^2 by grind)
  grind

theorem realize_pair (r z : K) (hr : 1 ≤ 2*r) (Hr : r ≤ 2)
    (hz : 1 ≤ 2*z) (Hz : 4*z ≤ 3)
    (root : K → K) (square : ∀ a, 0 ≤ a → (root a)^2=a) (pos : ∀ a, 0 ≤ a → 0 ≤ root a) :
    ∃ c v, c^2+v^2=r^2 ∧ (1-c)^2+v^2=(z*(1+r))^2 ∧ 1 ≤ 4*v := by
  let c := (1+r^2-z^2*(1+r)^2)/2
  have ec : 2*c=1+r^2-z^2*(1+r)^2 := by
    have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
    unfold c;rw [Field.div_eq_mul_inv];grind
  have h := patch r z c hr Hr hz Hz ec
  have hp : 0 ≤ r^2-c^2 := by grind
  let v := root (r^2-c^2)
  have hv : v^2=r^2-c^2 := square _ hp
  have hn : 0 ≤ v := pos _ hp
  refine ⟨c,v,by grind,by grind,?_⟩
  by_cases ok : 1 ≤ 4*v
  · exact ok
  have := OrderedRing.mul_pos (show 0 < 1-4*v by grind) (show 0 < 1+4*v by grind)
  grind

-- Each edge parameter pair induces the triangular observation map
-- (a,b) -> (a+mix*b,g*b) after subtracting the separately measured
-- local skip. This also holds for differences of ANY two sets of weights.
theorem factors (r c v : K) (hr : 1 ≤ 2*r) (hi : r ≤ 2)
    (norm : c^2+v^2=r^2) (h : 1 ≤ 4*v) :
    1 ≤ 20*(v/(1+c^2+v^2)) ∧ (c/2/(1+c^2+v^2))^2 ≤ 1 := by
  let D := 1+c^2+v^2
  have h1 := nn c
  have h2 := nn v
  have h3 := OrderedRing.mul_nonneg (show 0 ≤ 2-r by grind) (show 0 ≤ 2+r by grind)
  have hd : 1 ≤ D ∧ D ≤ 5 := by unfold D;grind
  have eq (x : K) : (x/D)*D=x := by
    have := Field.mul_inv_cancel (show D≠0 by grind)
    rw [Field.div_eq_mul_inv];grind
  change 1 ≤ 20*(v/D) ∧ (c/2/D)^2 ≤ 1
  constructor
  · have := eq v
    by_cases ok : 1 ≤ 20*(v/D)
    · exact ok
    have := OrderedRing.mul_pos (show 0 < 1-20*(v/D) by grind) (show 0 < D by grind)
    grind
  · have hc : 2*(c/2/D)*D=c := by
      have := eq (c/2)
      have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
      have e : 2*(c/2)=c := by rw [Field.div_eq_mul_inv];grind
      grind
    have e : 4*(c/2/D)^2*D^2=c^2 := by
      calc
       _ = (2*(c/2/D)*D)^2 := by grind
       _ = c^2 := by rw [hc]
    have := OrderedRing.mul_nonneg (nn (c/2/D))
       (OrderedRing.mul_nonneg (show 0 ≤ D-1 by grind) (show 0 ≤ D+1 by grind))
    grind

theorem independent (m g a b : K) (h : 1 ≤ 20*g) :
    ∃ x y, x+m*y=a ∧ g*y=b := by
  have := Field.mul_inv_cancel (show g≠0 by grind)
  exact ⟨a-m*(b/g),b/g,by grind,by rw [Field.div_eq_mul_inv];grind⟩

theorem lower (a b m g : K) (hg : 1 ≤ 20*g) (hm : m^2 ≤ 1) :
    a^2+b^2 ≤ 1200*((a+m*b)^2+(g*b)^2) := by
  have := nn (a+2*m*b)
  have := nn (a+m*b)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-m^2 by grind) (nn b)
  have := OrderedRing.mul_nonneg
    (OrderedRing.mul_nonneg (show 0 ≤ 20*g-1 by grind) (show 0 ≤ 20*g+1 by grind)) (nn b)
  grind

-- No parameter can change the two axes while leaving the whole
-- observation family identical. The witness uses shared values over cells.
theorem shared {I : Type} (m g : I → K) (h : ∀ i, 1 ≤ 20*g i)
    (a b : I → K) :
    ∃ x y : I → K, ∀ i, x i+m i*y i=a i ∧ g i*y i=b i := by
  refine ⟨fun i => a i-m i*(b i/g i), fun i => b i/g i, ?_⟩
  intro i
  have hi := h i
  have := Field.mul_inv_cancel (show g i≠0 by grind)
  dsimp only
  rw [Field.div_eq_mul_inv]
  grind
end Geometry
#print axioms Geometry.patch
#print axioms Geometry.realize_pair
#print axioms Geometry.factors
#print axioms Geometry.shared
#print axioms Geometry.lower
