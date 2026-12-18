import Paths
import Scalar
import Frobenius
open Lean.Grind GraphBound Paths
namespace Certified
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K] {n r : Nat}
set_option maxHeartbeats 2000000

open Frobenius
structure Sqrt (K : Type) [Field K] [LE K] where
  root : K → K
  law : ∀ v, 0 ≤ v → (root v)^2=v
  positive : ∀ v, 0 ≤ v → 0 ≤ root v

theorem cauchy (x y : Vec K) (a b : K) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hx : sq x = a^2) (hy : sq y = b^2) : dot x y ≤ a*b := by
  have h : 0 ≤ sq x * sq y - (dot x y)^2 := by
    have := Scalar.nn (x 0*y 1-x 1*y 0)
    have := Scalar.nn (x 0*y 2-x 2*y 0)
    have := Scalar.nn (x 1*y 2-x 2*y 1)
    unfold sq dot
    grind
  rw [hx,hy] at h
  by_cases ok : dot x y ≤ a*b
  · exact ok
  have := OrderedRing.mul_nonneg ha hb
  have := OrderedRing.mul_pos (show 0 < dot x y-a*b by grind)
    (show 0 < dot x y+a*b by grind)
  grind

theorem gate (root : Sqrt K) (x y h : Vec K) :
    distSq (fuse x h) (fuse y h) ≤ distSq x y := by
  have hx := sq_nonneg x
  have hy := sq_nonneg y
  have hh := sq_nonneg h
  by_cases hist : sq h = 0
  · have zero : h = fun _ => 0 := funext (sq_eq_zero h hist)
    rw [zero, fuse_zero_history, fuse_zero_history]
    have : distSq (fun _ => (0:K)) (fun _ => 0) = 0 := by unfold distSq sq dot;grind
    rw [this]
    exact sq_nonneg _
  let a := root.root (sq x)
  let b := root.root (sq y)
  let c := root.root (sq h)
  have ha : 0 ≤ a := root.positive _ hx
  have hb : 0 ≤ b := root.positive _ hy
  have hc : 0 ≤ c := root.positive _ hh
  have ea : a^2=sq x := root.law _ hx
  have eb : b^2=sq y := root.law _ hy
  have ec : c^2=sq h := root.law _ hh
  have hF := fuse_bound x y h
  have hs := Scalar.bound a b c (dot x y) ha hb hc (cauchy x y a b ha hb ea.symm eb.symm)
  dsimp only at hs hF
  rw [ea,eb,ec] at hs
  have hd : distSq x y = sq x+sq y-2*dot x y := by unfold distSq sq dot;grind
  rw [← hd] at hs
  have hp := OrderedRing.mul_pos (show 0 < sq x+sq h by grind)
    (show 0 < sq y+sq h by grind)
  by_cases ok : distSq (fuse x h) (fuse y h) ≤ distSq x y
  · exact ok
  have := OrderedRing.mul_pos (OrderedRing.mul_pos hp hp)
    (show 0 < distSq (fuse x h) (fuse y h) - distSq x y by grind)
  grind

private theorem monotone {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    sum f ≤ sum g := by
  unfold sum
  induction List.finRange n with
  | nil => exact Std.le_refl _
  | cons i s ih =>
    change f i + total s f ≤ g i + total s g
    have := h i
    grind
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem split (f g : Fin n → K) (s : K) :
    sum (fun i => f i + s*g i) = sum f + s * sum g := by
  unfold sum
  induction List.finRange n with
  | nil => simp [total];grind
  | cons i l ih =>
    change f i+s*g i+total l _ = f i+total l f + s*(g i+total l g)
    rw [ih];grind

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem vect (x y : Signal n 3 K) :
    distanceSq x y = sum (fun i => distSq (x i) (y i)) := by
  let t := fun k i => (x i k-y i k)^2
  have e : (fun i => distSq (x i) (y i)) =
      (fun i => (t 0 i + 1*t 1 i) + 1*t 2 i) := by
    funext i;unfold distSq sq dot t;grind
  rw [e,split,split]
  change sum (n:=3) (fun k => sum (t k)) = _
  have h : ∀ v : Fin 3 → K, sum v = v 0+(v 1+(v 2+0)) := by
    intro v;rfl
  rw [h];grind

def activation (x h : Signal n 3 K) : Signal n 3 K := fun i => fuse (x i) (h i)
theorem contract (root : Sqrt K) (x y h : Signal n 3 K) :
    distanceSq (activation x h) (activation y h) ≤ distanceSq x y := by
  rw [vect,vect]
  exact monotone (fun i => gate root (x i) (y i) (h i))

variable [DecidableLT K]
theorem disk (root : Sqrt K) (G : Graph n K)
    {f : Signal n r K} {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c)
    (x x' s h : Signal n 3 K) :
    576 * energy (residual (local2 G f a B c activation x s h)
      (local2 G f a B c activation x' s h) x x') ≤ distanceSq x x' :=
  fixed_history G hf w activation (contract root) x x' s h
end Certified
#print axioms Certified.gate
#print axioms Certified.disk
