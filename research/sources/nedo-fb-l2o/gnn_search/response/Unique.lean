import Geometry
import Spline
open Lean.Grind
namespace Unique
set_option maxHeartbeats 1800000
variable {K : Type} [Field K]
-- Shift a constant from the spatial field to the material field. If we
-- stored all material knots this would be a continuous null direction.
theorem free_offset (a g t : K) : a+t+(g-t)=a+g := by grind
theorem anchor {I J :Type} (i0 : I) (j0 : J)
    (a b : I → K) (g f : J → K) (z : g j0=0) (w : f j0=0)
    (eq : ∀ i j, a i+g j=b i+f j) : a=b ∧ g=f := by
  have h : a=b := funext fun i => by have := eq i j0;grind
  exact ⟨h,funext fun j => by have := eq i0 j;grind⟩

-- Reconstruction of the material and history coefficients, including
-- the signed projection term E. Lower-case p,m,w are observable readings.
theorem decode [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] (z b c e p m w : K)
    (hp : 2*p=z+c+e) (hm : 2*m=z+c-e)
    (hw : 3*w=z+b+c+e)
    (h2 : (2:K) ≠ 0) :
    c=p+m-z ∧ e=p-m ∧ b=3*w-2*p := by
  have := Field.mul_inv_cancel h2
  grind

-- Single-state invisibility of the split is genuine when there is no
-- old motion. Identifiability below uses a FAMILY of observations.
theorem cold_kernel (s a b c d e f g : K) :
    s*a+0*b+0*c+0*d=s*a+0*e+0*f+0*g := by grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
-- Edge j=e1 to i=(u,v,0). Shared table entries a,b. Unobserved history
-- is cleared, physical fraction at anchor. y=(p,q,0) is the actual action.
theorem spatial (u v a b p q : K) (hv : 1 ≤ 4*v) (hu : u^2+v^2 ≤ 1)
    (hx : 2*p=(u+1)*a+(u-1)*b) (hy : 2*q=v*(a+b)) :
    a^2+b^2 ≤ 64*(p^2+q^2) := by
  have id : v*a=v*p+(1-u)*q ∧ v*b= -v*p+(1+u)*q := by grind
  have e1 : (v*a)^2+(v*b)^2+((1-u)*p-v*q)^2+((1+u)*p+v*q)^2 =
      2*(1+u^2+v^2)*(p^2+q^2) := by rw [id.1,id.2];grind
  have := Geometry.nn ((1-u)*p-v*q)
  have := Geometry.nn ((1+u)*p+v*q)
  have hg := OrderedRing.mul_nonneg (show 0 ≤ 4*v-1 by grind) (show 0 ≤ 4*v+1 by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 16*v^2-1 by grind)
    (show 0 ≤ a^2+b^2 by have := Geometry.nn a;have := Geometry.nn b;grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-u^2-v^2 by grind)
    (show 0 ≤ p^2+q^2 by have := Geometry.nn p; have := Geometry.nn q;grind)
  grind

-- Construct any two desired components on each knot, with finite size
-- certificate independent of the number of knots.
theorem targets (u v p q eps : K) (hv : 1 ≤ 4*v) (hu : u^2+v^2 ≤ 1)
    (bx : -eps ≤ p ∧ p ≤ eps) (byy : -eps ≤ q ∧ q ≤ eps) :
    ∃ a b, 2*p=(u+1)*a+(u-1)*b ∧ 2*q=v*(a+b) ∧
      (-9*eps ≤ a ∧ a ≤ 9*eps) ∧ (-9*eps ≤ b ∧ b ≤ 9*eps) := by
  let f := q/v
  have vf : v*f=q := by
    have := Field.mul_inv_cancel (show v≠0 by grind)
    unfold f;rw [Field.div_eq_mul_inv];grind
  have ru : -1 ≤ u ∧ u ≤ 1 := by
    have := Geometry.nn v
    have := Geometry.nn (u-1)
    have := Geometry.nn (u+1)
    grind
  have fb : -4*eps ≤ f ∧ f ≤ 4*eps := by
    by_cases h : 0 ≤ f
    · have := OrderedRing.mul_nonneg (show 0 ≤ 4*v-1 by grind) h
      grind
    · have := OrderedRing.mul_nonneg (show 0 ≤ 4*v-1 by grind) (show 0 ≤ -f by grind)
      grind
  refine ⟨p+(1-u)*f,-p+(1+u)*f,?_⟩
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-u by grind) (show 0 ≤ 4*eps-f by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-u by grind) (show 0 ≤ 4*eps+f by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1+u by grind) (show 0 ≤ 4*eps-f by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1+u by grind) (show 0 ≤ 4*eps+f by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-u by grind) (show 0 ≤ eps by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1+u by grind) (show 0 ≤ eps by grind)
  grind

theorem physical (p m w z c b e : K)
    (hp : 2*p=z+c+e) (hm : 2*m=z+c-e)
    (hw : 3*w=z+b+c+e) :
    b^2+c^2+e^2 ≤ 16*p^2+8*m^2+18*w^2+2*z^2 := by
  obtain ⟨hc,he,hb⟩ := decode z b c e p m w hp hm hw (by grind)
  rw [hc,hb,he]
  have := Geometry.nn (3*w+2*p)
  have := Geometry.nn (p+m+z)
  have := Geometry.nn (p+m)
  have := Geometry.nn (p-m)
  grind

theorem offset_cost (a z : K) : 2*(z-a)^2 ≤ 6*z^2+3*a^2 := by
  have := Geometry.nn (2*z+a);grind

-- At unit inputs, cosine 1/2 and z=1/2, the two columns are orthogonal.
theorem read_unit (a b p q v : K) (hv : 4*v^2=3)
    (hx : 4*p=3*a-b) (hy : 2*q=v*(a+b)) :
    a^2+b^2 ≤ 4*(p^2+q^2) := by
  have e : 4*q^2= v^2*(a+b)^2 := by
    rw [show 4*q^2=(2*q)^2 by grind,hy];grind
  have ea : 16*p^2=(3*a-b)^2 := by rw [show 16*p^2=(4*p)^2 by grind,hx]
  have eb : 16*q^2=3*(a+b)^2 := by
    rw [show 16*q^2=4*(4*q^2) by grind,e]
    rw [show 4*(v^2*(a+b)^2)=4*v^2*(a+b)^2 by grind,hv]
  have e3 : 4*(p^2+q^2) = 3*a^2+b^2 := by
    have vv : 4*(4*(p^2+q^2))=4*(3*a^2+b^2) := by
      rw [show 4*(4*(p^2+q^2))=16*p^2+16*q^2 by grind, ea, eb];grind
    grind
  have := Geometry.nn a
  grind

-- Sum the spatial estimate excluding the common (1/2,1/2) knot,
-- the joint reconstruction bound there, and history-only observations.
theorem full (spatial common history ds dc dh : K)
    (s : spatial ≤ 64*ds) (c : common ≤ 72*dc) (h : 4*history ≤ 25*dh)
    (ns : 0 ≤ ds) (nh : 0 ≤ dh) :
    spatial+common+history ≤ 72*(ds+dc+dh) := by grind

-- Directly combine the anchor count, off-anchor sums and physical reads.
theorem join (a2 other allWeights terms readout : K)
    (ha : 0 ≤ a2) (ho : 0 ≤ other)
    (termsBound : 2*terms ≤ 6*other+24*a2)
    (q : allWeights ≤ a2+terms+2*(a2+other)+18*readout) :
    allWeights ≤ 18*(a2+other+readout) := by grind

-- Recovery lower bound yields injectivity and prohibits amplification
-- of the parameter norm along a bounded family of actions.
theorem no_flat (diff out bound : K) (eq : diff ≤ 72*out)
    (hb : out ≤ bound) : diff ≤ 72*bound := by grind
end Unique
#print axioms Unique.free_offset
#print axioms Unique.anchor
#print axioms Unique.spatial
#print axioms Unique.targets
#print axioms Unique.physical
#print axioms Unique.offset_cost
#print axioms Unique.read_unit
#print axioms Unique.full
#print axioms Unique.join
#print axioms Unique.no_flat
