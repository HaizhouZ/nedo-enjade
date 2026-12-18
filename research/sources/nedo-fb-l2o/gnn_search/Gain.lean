import Paths
open Lean.Grind GraphBound Paths
namespace Gain
variable {K : Type} [Field K] {n m : Nat}
def total2 (v : Signal n m K) := sum (fun c => sum (fun i => v i c))
theorem sumlin (f g : Fin n → K) (a b : K) :
    sum (fun i => a*f i + b*g i) = a*sum f + b*sum g := by
  unfold sum
  induction List.finRange n with
  | nil => simp [total];grind
  | cons i s ih =>
    change a*f i+b*g i+total s _ = a*(f i+total s f)+b*(g i+total s g)
    rw [ih];grind
theorem linear (x y : Signal n m K) (a b : K) :
    total2 (fun i k => a*x i k+b*y i k) = a*total2 x+b*total2 y := by
  unfold total2
  have hi (k : Fin m) := sumlin (fun i => x i k) (fun i => y i k) a b
  simp only [hi]
  exact sumlin _ _ a b

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
private theorem monotone {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    sum f ≤ sum g := by
  unfold sum
  induction List.finRange n with
  | nil => exact Std.le_refl _
  | cons i s ih =>
    change f i + total s f ≤ g i + total s g
    have := h i
    grind

def prod (x y : Signal n m K) := total2 (fun i k => x i k * y i k)
def square (x : Signal n m K) := fun i k => (x i k)^2
theorem part (x y : Signal n m K) (a b T U : K) (v z : Signal n m K)
    (cmp : ∀ i k, T*v i k+U*z i k ≤ a*x i k+b*y i k) :
    T*total2 v+U*total2 z ≤ a*total2 x+b*total2 y := by
  rw [← linear,← linear]
  apply monotone
  intro k
  exact monotone (fun i => cmp i k)
theorem response (x x' y y' : Signal n m K)
    (disk : 576 * energy (residual y y' x x') ≤ distanceSq x x') :
    distanceSq x x' ≤ 576 * distanceSq y y' ∧
    64 * distanceSq y y' ≤ distanceSq x x' ∧
    distanceSq x x' ≤ 24 * prod (diff x x') (diff y y') ∧
    8 * distanceSq y y' ≤ prod (diff x x') (diff y y') := by
  let sx := square (diff x x')
  let sy := square (diff y y')
  let xy := fun i k => diff x x' i k * diff y y' i k
  let sr := square (residual y y' x x')
  change 576 * total2 sr ≤ total2 sx at disk
  change total2 sx ≤ 576 * total2 sy ∧ 64 * total2 sy ≤ total2 sx ∧
    total2 sx ≤ 24 * total2 xy ∧ 8 * total2 sy ≤ total2 xy
  have aux (T U : K) (v z : Signal n m K)
      (ineq : ∀ i k, T*v i k+U*z i k ≤ 576*sr i k+(-1)*sx i k) :
      T*total2 v+U*total2 z ≤ 0 := by
    have := part sr sx 576 (-1) T U v z ineq
    grind
  have h (i : Fin n) (k : Fin m) :
      576*sr i k+(-1)*sx i k = 576*sy i k-96*xy i k+3*sx i k := by
    have inv := Field.mul_inv_cancel (show (12:K) ≠ 0 by grind)
    let p := diff x x' i k
    let q := diff y y' i k
    have eq : 12*(q-p/12) = 12*q-p := by rw [Field.div_eq_mul_inv];grind
    change 576*(q-p/12)^2+(-1)*p^2 = 576*q^2-96*(p*q)+3*p^2
    have h1 : 576*(q-p/12)^2=4*(12*(q-p/12))^2 := by grind
    rw [h1,eq];grind
  have one (i : Fin n) (k : Fin m) : 0 ≤ sx i k-48*xy i k+576*sy i k := by
    have a : 0 ≤ (diff x x' i k - 24*diff y y' i k)^2 := OrderedRing.sq_nonneg
    unfold sx xy sy square
    grind
  have two (i : Fin n) (k : Fin m) : 0 ≤ sx i k-16*xy i k+64*sy i k := by
    have a : 0 ≤ (diff x x' i k - 8*diff y y' i k)^2 := OrderedRing.sq_nonneg
    unfold sx xy sy square
    grind
  have l := aux 1 (-576) sx sy (by intro i k;rw [h];have := one i k;grind)
  have u := aux 192 (-3) sy sx (by intro i k;rw [h];have := two i k;grind)
  have w := aux 2 (-48) sx xy (by intro i k;rw [h];have := one i k;grind)
  have p := aux 384 (-48) sy xy (by intro i k;rw [h];have := two i k;grind)
  grind
end Gain
#print axioms Gain.response
