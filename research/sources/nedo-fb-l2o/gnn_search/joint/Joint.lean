import Geometry
import Bounds
import Trial
import Spline
import Units
open Lean.Grind Frobenius
namespace Joint
set_option maxHeartbeats 1200000
variable {K : Type} [Field K]
def sc (e : K) (a : Vec K) := fun i => e*a i

theorem Tscale (e : K) (he : e≠0) (x y : Vec K) :
    fuse (sc e x) (sc e y)=sc e (fuse x y) := by
  have h := Laws.hom (n:=1) (fun _ => x) (fun _ => y) e he
  exact congrFun h 0

-- For each edge the three norms scale by e, including the separation norm.
theorem invariant [DecidableEq K] (e a u w : K) (he : e≠0) :
    GraphRule.ratio (e*u) (e*a+e*u)=GraphRule.ratio u (a+u) ∧
    GraphRule.ratio (e*w) (e*a+e*u)=GraphRule.ratio w (a+u) := by
  rw [show e*a+e*u=e*(a+u) by grind]
  exact ⟨GraphRule.common_ratio _ _ _ he,GraphRule.common_ratio _ _ _ he⟩

-- Once ratios are fixed by invariant, both spatial and temporal
-- coefficient functions see exactly the same arguments, without
-- restrictions on the trained entries beyond their declared domain.
theorem homogeneous (e : K) (he : e≠0) (a u h s : Vec K) (p A B C D : K) :
    Observable.node (sc e a) (sc e u) (sc e h) (sc e s) p A B C D =
    sc e (Observable.node a u h s p A B C D) := by
  funext i
  unfold Observable.node
  rw [Tscale _ he,Tscale _ he,Tscale _ he]
  unfold sc; grind

theorem metric (s g m mg : K) (iso : g*g*mg=m) :
    (g*s)^2*mg=s^2*m := by rw [←iso];grind

def neg (x : Vec K) : Vec K := fun i => -(x i)
theorem even (x y : Vec K) : fuse (neg x) y=fuse x y := by
  have ex : sq (neg x)=sq x := by unfold sq dot neg;grind
  have ed : dot (neg x) y= -dot x y := by unfold dot neg;grind
  funext i
  unfold fuse;rw [ex,ed];unfold neg;grind

-- Choose a constant nonzero spatial coefficient for T and set others to zero.
-- A central e1 vertex receives opposite leaves. The two neighbor means vanish.
variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
theorem cancel (w : K) (hw : w≠0) :
    let a : Vec K := Observable.e1
    let b : Vec K := Observable.e2 1
    w*(fuse a a 0 + fuse (neg a) a 0) ≠
      w*(fuse b a 0 + fuse (neg b) a 0) := by
  dsimp only
  rw [even,even]
  have aa : fuse (Observable.e1 : Vec K) Observable.e1 0 = (1/2)/2 := by
    have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
    simp [fuse,sq,dot,Observable.e1]
    grind
  have bb : fuse (Observable.e2 1 : Vec K) Observable.e1 0 = 1/2 := by
    simp [fuse,sq,dot,Observable.e1,Observable.e2]
    all_goals grind
  rw [aa,bb]
  have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
  have := Field.mul_inv_cancel hw
  simp only [Field.div_eq_mul_inv]
  grind

-- Same observed nonzero b, different unobserved scalar curvatures.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem ambiguity (b H J d : K) (ne : b≠0) (different : H≠J) :
    ¬ (H*d=b ∧ J*d=b) := by
  intro h
  have := Field.mul_inv_cancel (show d≠0 by grind)
  grind

-- A single physical observation step writes the accepted displacement;
-- reset takes precedence over acceptance.
def store {X : Type} (reset accepted : Bool) (zero old fresh : X) :=
  if reset then zero else if accepted then fresh else old
theorem policy_state {X : Type} (zero old fresh : X) (b : Bool) :
    store true b zero old fresh = zero ∧ store false false zero old fresh=old ∧
    store false true zero old fresh=fresh := by simp [store]

-- An open coefficient neighborhood always exists. For a table with
-- n intervals per axis, the shortest interval is 1/(4n). If
-- 8*n*denominator*radius ≤ 1 then adjacent differences satisfy
-- the slope bound. All coordinates can vary independently there.
theorem interior (n den radius a b : K)
    (hn : 0 < n) (hd : 0 < den) (hr : 8*n*den*radius ≤ 1)
    (boxA : -radius ≤ a ∧ a ≤ radius) (boxB : -radius ≤ b ∧ b ≤ radius) :
    -1 ≤ 4*n*den*(a-b) ∧ 4*n*den*(a-b) ≤ 1 := by
  have hp := OrderedRing.mul_pos hn hd
  have := OrderedRing.mul_nonneg (show 0 ≤ n*den by grind)
    (show 0 ≤ 2*radius-a+b by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ n*den by grind)
    (show 0 ≤ 2*radius+a-b by grind)
  grind
end Joint
#print axioms Joint.invariant
#print axioms Joint.homogeneous
#print axioms Joint.metric
#print axioms Joint.cancel
#print axioms Joint.ambiguity
#print axioms Joint.policy_state
#print axioms Joint.interior
