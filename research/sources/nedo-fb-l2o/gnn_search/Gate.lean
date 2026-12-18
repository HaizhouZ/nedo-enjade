import L2O
open Lean.Grind
namespace Gate
set_option maxHeartbeats 1500000
variable {K : Type} [Field K] [DecidableEq K]

-- X = |x|², H = |h|², S = dot(x,h). One component at a time.
def fuse (x h X H S : K) :=
  GraphRule.ratio (2*X*h-S*x) (2*(X+H))
theorem homogeneous (x h X H S e : K) (he : e ≠ 0) :
    fuse (e*x) (e*h) (e^2*X) (e^2*H) (e^2*S) = e*fuse x h X H S := by
  have n : 2*(e^2*X)*(e*h)-(e^2*S)*(e*x)=e^2*(e*(2*X*h-S*x)) := by grind
  have d : 2*(e^2*X+e^2*H)=e^2*(2*(X+H)) := by grind
  unfold fuse
  rw [n,d,GraphRule.common_ratio _ _ _ (by grind)]
  unfold GraphRule.ratio
  split <;> grind

theorem zero (h H : K) : fuse 0 h 0 H 0 = 0 := by
  unfold fuse GraphRule.ratio
  split <;> grind

-- Linearity in the components with the three Gram entries held fixed
-- commutes with every orthogonal change of basis preserving those entries.
theorem frame (x y z h i j a b c X H S : K) :
    fuse (a*x+b*y+c*z) (a*h+b*i+c*j) X H S =
      a*fuse x h X H S+b*fuse y i X H S+c*fuse z j X H S := by
  unfold fuse GraphRule.ratio
  split <;> grind

section
omit [DecidableEq K]
variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
theorem sq (x : K) : 0 ≤ x^2 := OrderedRing.sq_nonneg

-- For a fixed unit direction u, |(I-uuᵀ/2)v|² = |v|²-3(uᵀv)²/4.
theorem projection (normSq dot : K) :
    4*normSq-4*dot^2+dot^2 ≤ 4*normSq := by
  have := sq dot
  grind

-- Fixed x. A=|x|², u=|h|², v=|h'|², w=h·h'. Clear positive
-- denominators for the radial map h -> A h / (A+|h|²). A=0 is constant.
theorem history (A u v w : K) (ha : 0 ≤ A) (hu : 0 ≤ u) (hv : 0 ≤ v)
    (dist : 0 ≤ u+v-2*w) :
    A^2*(u*(A+v)^2+v*(A+u)^2-2*w*(A+u)*(A+v)) ≤
          ((A+u)*(A+v))^2*(u+v-2*w) := by
  let P := (A+u)*(A+v)
  have hn : 0 ≤ P-A^2 := by
    have := OrderedRing.mul_nonneg ha hu
    have := OrderedRing.mul_nonneg ha hv
    have := OrderedRing.mul_nonneg hu hv
    unfold P
    grind
  have hp : 0 ≤ P := by have := sq A; grind
  have h1 := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hp hn) dist
  have h2 := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg (sq A) ha) (sq (u-v))
  have eq : P^2*(u+v-2*w)-A^2*(u*(A+v)^2+v*(A+u)^2-2*w*(A+u)*(A+v)) =
     P*(P-A^2)*(u+v-2*w)+A^2*A*(u-v)^2 := by unfold P; grind
  change _ ≤ P^2*(u+v-2*w)
  grind

-- Fixed history of length r. Sort current lengths a≥b. Separate
-- |g(a)-g(b)| r with g(a)=a²/(a²+r²), and the rotation of the projection.
theorem radial (a b r : K) :
    4*r^3*(a+b) ≤ 3*((a^2+r^2)*(b^2+r^2)) := by
  have h : 3*(3*((a^2+r^2)*(b^2+r^2))-4*r^3*(a+b)) =
    9*(a*b)^2 + (r*(3*a-2*r))^2 + (r*(3*b-2*r))^2 + (r^2)^2 := by grind
  have := sq (a*b)
  have := sq (r*(3*a-2*r))
  have := sq (r*(3*b-2*r))
  have := sq (r^2)
  grind

theorem radial_step (a b r R : K) (h : b ≤ a)
    (den : 0 < (a^2+r^2)*(b^2+r^2))
    (change : R*((a^2+r^2)*(b^2+r^2)) =
      (a^2*(b^2+r^2)-b^2*(a^2+r^2))*r) :
    4*R ≤ 3*(a-b) := by
  have h1 := radial a b r
  have h2 := OrderedRing.mul_nonneg (show 0 ≤ a-b by grind)
    (show 0 ≤ 3*((a^2+r^2)*(b^2+r^2))-4*r^3*(a+b) by grind)
  by_cases hh : 4*R ≤ 3*(a-b)
  · exact hh
  have := OrderedRing.mul_pos (show 0 < 4*R-3*(a-b) by grind) den
  grind

-- Unit u,v. (P_u-P_v)h=(u-v)(u·h)+v((u-v)·h).
-- Triangle and Cauchy give 2r|u-v|, with a factor 1/2 in T.
theorem angular_step (b r t V : K) (hb : 0 ≤ b) (ht : 0 ≤ t)
    (den : 0 < b^2+r^2)
    (change : V*(b^2+r^2) ≤ r*b^2*t) :
    2*V ≤ b*t := by
  have := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hb ht) (sq (r-b))
  by_cases hh : 2*V ≤ b*t
  · exact hh
  have := OrderedRing.mul_pos (show 0 < 2*V-b*t by grind) den
  grind

-- d=|x-y|, t=|u-v|. R,V are the preceding two contributions.
theorem fuse_increment (a b t R V gapSq change : K)
    (hb : 0 ≤ b) (hab : b ≤ a) (dist : gapSq=(a-b)^2+a*b*t^2)
    (rad : 4*R ≤ 3*(a-b)) (ang : 2*V ≤ b*t)
    (nonneg : 0 ≤ change) (tri : change ≤ R+V) :
    change^2 ≤ gapSq := by
  have h := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg hb (show 0 ≤ a-b by grind)) (sq t)
  have lo : 0 ≤ 3*(a-b)+2*b*t-4*change := by grind
  have hi : 0 ≤ 3*(a-b)+2*b*t+4*change := by grind
  have := OrderedRing.mul_nonneg lo hi
  have := sq (2*(a-b)-3*b*t)
  have := sq (a-b)
  have := sq (b*t)
  have e : 16*((a-b)^2+(b*t)^2)-(3*(a-b)+2*b*t)^2 =
    (2*(a-b)-3*b*t)^2+3*(a-b)^2+3*(b*t)^2 := by grind
  grind
end
end Gate
#print axioms Gate.homogeneous
#print axioms Gate.frame
#print axioms Gate.history
#print axioms Gate.radial_step
#print axioms Gate.angular_step
#print axioms Gate.fuse_increment
