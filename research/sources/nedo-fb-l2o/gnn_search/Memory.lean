import Laws
import Gate
open Lean.Grind GraphBound Paths Frobenius Certified
namespace Memory
set_option maxHeartbeats 1800000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K] {n r : Nat}

-- Clear denominators. M = |x|² I - x xᵀ/2.
def project (x h : Vec K) := fun i => sq x*h i-x i*(dot x h/2)
def crossed (x h v : Vec K) := fun i => (sq x+sq v)*h i-(sq x+sq h)*v i

theorem reduce (x h : Vec K) : sq (project x h) ≤ (sq x)^2 * sq h := by
  have id : 4*sq (project x h) = 4*(sq x)^2*sq h - 3*sq x*(dot x h)^2 := by
    let a := sq x
    let b := dot x h/2
    have two : 2*b = dot x h := by
      have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
      unfold b;rw [Field.div_eq_mul_inv];grind
    have e : sq (project x h) = a^2*sq h - 2*a*b*dot x h + b^2*sq x := by
      change sq (fun i => a*h i-x i*b) = _
      unfold sq dot
      grind
    rw [e,← two]
    unfold a
    grind
  have := OrderedRing.mul_nonneg (sq_nonneg x) (Scalar.nn (dot x h))
  grind

theorem past (x h v : Vec K) :
    distSq (fuse x h) (fuse x v) ≤ distSq h v := by
  have hx := sq_nonneg x
  have hh := sq_nonneg h
  have hv := sq_nonneg v
  by_cases zero : sq x = 0
  · have hz : x = fun _ => 0 := funext (sq_eq_zero x zero)
    rw [hz,fuse_zero_current,fuse_zero_current]
    have : distSq (fun _ => (0:K)) (fun _ => 0) = 0 := by unfold distSq sq dot;grind
    rw [this];exact sq_nonneg _
  let D := (sq x+sq h)*(sq x+sq v)
  have hd : 0 < D := OrderedRing.mul_pos (by grind) (by grind)
  have linear (k : Fin 3) :
      D*(fuse x h k - fuse x v k) = project x (crossed x h v) k := by
    have dotH : dot x (crossed x h v) =
      (sq x+sq v)*dot x h - (sq x+sq h)*dot x v := by unfold dot crossed;grind
    have ih := Field.mul_inv_cancel (show sq x+sq h ≠ 0 by grind)
    have iv := Field.mul_inv_cancel (show sq x+sq v ≠ 0 by grind)
    unfold D fuse project
    rw [dotH]
    unfold crossed
    simp only [Field.div_eq_mul_inv]
    grind
  have eq : D^2*distSq (fuse x h) (fuse x v) = sq (project x (crossed x h v)) := by
    unfold distSq
    rw [sq_sum,sq_sum,← linear,← linear,← linear]
    grind
  have ub := reduce x (crossed x h v)
  have len : sq (crossed x h v) = sq h*(sq x+sq v)^2+sq v*(sq x+sq h)^2-
      2*dot h v*(sq x+sq h)*(sq x+sq v) := by
    let a := sq x+sq h
    let b := sq x+sq v
    change sq (fun i => b*h i-a*v i) = sq h*b^2+sq v*a^2-2*dot h v*a*b
    unfold sq dot;grind
  have dist : 0 ≤ sq h+sq v-2*dot h v := by rw [← dist_identity];exact sq_nonneg _
  have gv := Gate.history (sq x) (sq h) (sq v) (dot h v) hx hh hv dist
  rw [← len,← dist_identity] at gv
  change _ ≤ D^2*distSq h v at gv
  by_cases ans : distSq (fuse x h) (fuse x v) ≤ distSq h v
  · exact ans
  have := OrderedRing.mul_pos (OrderedRing.mul_pos hd hd)
    (show 0 < distSq (fuse x h) (fuse x v) - distSq h v by grind)
  grind

theorem average_past (x h v : Signal n 3 K) :
    4*distanceSq (average x (activation x h)) (average x (activation x v)) ≤
      distanceSq h v := by
  have z (f : Fin n → K) : 4*sum f = sum (fun i => 4*f i) := by
    have := Gain.sumlin f f 2 2
    have eq : (fun i => 2*f i+2*f i)=(fun i => 4*f i) := by funext i;grind
    rw [eq] at this;grind
  rw [vect,vect,z]
  have p (i : Fin n) :
      4*distSq (average x (activation x h) i) (average x (activation x v) i) ≤ distSq (h i) (v i) := by
    have e (k : Fin 3) : 2*(average x (activation x h) i k-average x (activation x v) i k) =
       fuse (x i) (h i) k - fuse (x i) (v i) k := by
      have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
      unfold average activation;simp only [Field.div_eq_mul_inv];grind
    have scale : 4*distSq (average x (activation x h) i) (average x (activation x v) i) =
        distSq (fuse (x i) (h i)) (fuse (x i) (v i)) := by
      unfold distSq;rw [sq_sum,sq_sum]
      simp only [← e]
      grind
    rw [scale]
    exact past _ _ _
  unfold sum
  induction List.finRange n with
  | nil => exact Std.le_refl _
  | cons i s ih =>
    simp only [total,List.foldr_cons] at *
    have := p i
    grind

variable [DecidableLT K]
theorem feedback (G : Graph n K)
    {f : Signal n r K} {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c)
    (x h s u : Signal n 3 K) :
    let run := local2 G f a B c activation x
    36864 * distanceSq (run s h) (run u h) ≤ distanceSq s u ∧
    36864 * distanceSq (run s h) (run s u) ≤ distanceSq h u := by
  let V := fun z => average x (activation x z)
  let run := local2 G f a B c activation x
  have one : diff (run s h) (run u h) = act (weighted G.matrix f B) (diff (V s) (V u)) := by
    rw [← act_diff]
    funext i j;unfold run local2 V diff output;grind
  have two : diff (run s h) (run s u) =
      act G.matrix (act G.matrix (diag (vertex f c) (diff (V h) (V u)))) := by
    rw [← diag_diff,← act_diff,← act_diff]
    funext i j;unfold run local2 V diff output;grind
  obtain ⟨_,hb,hc⟩ := coefficients hf w
  have o := one_hop G f B hb (diff (V s) (V u))
  have t := two_hop G _ hc (diff (V h) (V u))
  have a1 := average_past x s u
  have a2 := average_past x h u
  change 4*energy (diff (V s) (V u)) ≤ _ at a1
  change 4*energy (diff (V h) (V u)) ≤ _ at a2
  change 36864 * energy (diff (run s h) (run u h)) ≤ _ ∧
         36864 * energy (diff (run s h) (run s u)) ≤ _
  rw [one,two]
  grind
end Memory
#print axioms Memory.past
#print axioms Memory.feedback
