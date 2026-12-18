import Std

/- Piecewise linear and bilinear interpolation on nonempty, strictly
   increasing, finite axes. Extension beyond the end knots is constant.
   Neither uniform spacing nor a prescribed numerical field is required. -/

open Lean.Grind
namespace Spline
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]
variable {n m : Nat}

def Box (M a : K) := -M ≤ a ∧ a ≤ M

def Ordered (t : Fin (n+1) → K) := ∀ i j, i.val < j.val → t i < t j

def Adj (t w : Fin (n+1) → K) (L : K) :=
  ∀ i : Fin n, Box (L * (t i.succ - t i.castSucc)) (w i.succ - w i.castSucc)

def tail (w : Fin (n+1) → K) (i : Fin n) := w i.succ

private theorem Box.weaken {a A B : K} (b : Box A a) (h : A ≤ B) : Box B a := by
  unfold Box at *
  grind

private theorem Box.swap {a b A : K} (p : Box A (a-b)) : Box A (b-a) := by
  unfold Box at *
  grind

private theorem Box.add {a b c A B : K} (p : Box A (b-a)) (q : Box B (c-b)) :
    Box (A+B) (c-a) := by
  unfold Box at *
  grind

private theorem le_cancel {a b d : K} (p : 0 < d) (h : a*d ≤ b*d) : a ≤ b := by
  by_cases w : a ≤ b
  · exact w
  have := OrderedRing.mul_pos (show 0 < a - b by grind) p
  grind

private theorem frac_eq (r d : K) (hd : 0 < d) : (r/d)*d = r := by
  have := Field.mul_inv_cancel (show d ≠ 0 by grind)
  rw [Field.div_eq_mul_inv]
  grind

private theorem frac_box {r d : K} (hd : 0 < d) (h : 0 ≤ r) (hh : r ≤ d) :
    0 ≤ r/d ∧ r/d ≤ 1 := by
  have := frac_eq r d hd
  constructor <;> apply le_cancel hd <;> grind

private theorem convex {a b t M : K} (ha : Box M a) (hb : Box M b)
    (ht : 0 ≤ t ∧ t ≤ 1) : Box M (a + t*(b-a)) := by
  obtain ⟨ha,ha'⟩ := ha
  obtain ⟨hb,hb'⟩ := hb
  have o : 0 ≤ 1 - t := by grind
  have := OrderedRing.mul_le_mul_of_nonneg_left ha o
  have := OrderedRing.mul_le_mul_of_nonneg_left hb ht.1
  have := OrderedRing.mul_le_mul_of_nonneg_left ha' o
  have := OrderedRing.mul_le_mul_of_nonneg_left hb' ht.1
  unfold Box
  grind

private theorem line_bound {l r x y a b L : K} (hr : l < r)
    (h : Box (L*(r-l)) (b-a)) (hxy : x ≤ y) :
    Box (L*(y-x)) ((a+(y-l)/(r-l)*(b-a))-(a+(x-l)/(r-l)*(b-a))) := by
  have p : 0 < r-l := by grind
  have f := frac_eq (x-l) (r-l) p
  have g := frac_eq (y-l) (r-l) p
  have dy : 0 ≤ y-x := by grind
  have hl := OrderedRing.mul_le_mul_of_nonneg_left h.1 dy
  have hu := OrderedRing.mul_le_mul_of_nonneg_left h.2 dy
  have e : ((a+(y-l)/(r-l)*(b-a))-(a+(x-l)/(r-l)*(b-a)))*(r-l) =
          (y-x)*(b-a) := by
    calc
      _ = (((y-l)/(r-l))*(r-l) - ((x-l)/(r-l))*(r-l))*(b-a) := by grind
      _ = _ := by rw [f,g]; grind
  constructor <;> apply le_cancel p <;> grind

variable [DecidableLE K]

private def seg (l r a b x : K) :=
  if x ≤ l then a else a+(x-l)/(r-l)*(b-a)

private theorem seg_end {l r : K} (h : l < r) (a b : K) : seg l r a b r = b := by
  have q : (r-l)/(r-l)=1 := by
    rw [Field.div_eq_mul_inv, Field.mul_inv_cancel (show r-l≠0 by grind)]
  unfold seg
  rw [if_neg (show ¬ r ≤ l by grind), q]
  grind

private theorem seg_bound {l r x y a b L : K} (hr : l < r)
    (h : Box (L*(r-l)) (b-a)) (hxy : x ≤ y) (pos : 0 ≤ L) :
    Box (L*(y-x)) (seg l r a b y - seg l r a b x) := by
  unfold seg
  by_cases c : y ≤ l
  · have := OrderedRing.mul_nonneg pos (show 0 ≤ y-x by grind)
    unfold Box
    grind
  rw [if_neg c]
  by_cases d : x ≤ l
  · rw [if_pos d]
    have z := line_bound (x:=l) (y:=y) hr h (by grind)
    rw [show l-l=0 by grind, Field.div_eq_mul_inv (0:K)] at z
    have e : (a+0*(r-l)⁻¹*(b-a))=a := by grind
    rw [e] at z
    exact z.weaken (OrderedRing.mul_le_mul_of_nonneg_left (by grind) pos)
  rw [if_neg d]
  exact line_bound hr h hxy

private theorem seg_diff {l r x a b c d M : K} (hr : l < r) (hx : x ≤ r)
    (h : Box M (a-c)) (g : Box M (b-d)) :
    Box M (seg l r a b x - seg l r c d x) := by
  unfold seg
  by_cases f : x ≤ l
  · rw [if_pos f, if_pos f]; exact h
  rw [if_neg f, if_neg f]
  have ht := frac_box (r:=x-l) (d:=r-l) (by grind) (by grind) (by grind)
  have p := convex h g ht
  unfold Box at *
  grind

private def interp : (n : Nat) → (Fin (n+1) → K) → (Fin (n+1) → K) → K → K
  | 0, _, w, _ => w 0
  | n+1, t, w, x =>
      if x ≤ t (Fin.succ 0)
      then seg (t 0) (t (Fin.succ 0)) (w 0) (w (Fin.succ 0)) x
      else interp n (tail t) (tail w) x

def linear (t w : Fin (n+1) → K) (x : K) := interp n t w x

def bilinear (t : Fin (n+1) → K) (u : Fin (m+1) → K)
    (w : Fin (n+1) → Fin (m+1) → K) (x y : K) :=
  linear t (fun i => linear u (w i) y) x

omit [DecidableLE K] [Field K] [LE K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
private theorem Ordered.drop {t : Fin (n+2) → K} (h : Ordered t) : Ordered (tail t) := by
  intro i j p
  exact h i.succ j.succ (Nat.succ_lt_succ p)

omit [DecidableLE K] [Field K] [LE K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
private theorem Ordered.first {t : Fin (n+2) → K} (h : Ordered t) :
    t 0 < t (Fin.succ 0) := h _ _ (by simp)

section
omit [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
omit [DecidableLE K] in
private theorem Adj.drop {t w : Fin (n+2) → K} {L : K} (h : Adj t w L) :
    Adj (tail t) (tail w) L := fun i => h i.succ

private theorem first_case {t w : Fin (n+2) → K} {x : K} (h : x ≤ t (Fin.succ 0)) :
    linear t w x = seg (t 0) (t (Fin.succ 0)) (w 0) (w (Fin.succ 0)) x := by
  rw [linear, interp, if_pos h]

private theorem tail_case {t w : Fin (n+2) → K} {x : K} (h : ¬ x ≤ t (Fin.succ 0)) :
    linear t w x = linear (tail t) (tail w) x := by
  rw [linear, interp, if_neg h]
  rfl

end

theorem below {t : Fin (n+1) → K} (ot : Ordered t) (w : Fin (n+1) → K)
    {x : K} (h : x ≤ t 0) : linear t w x = w 0 := by
  cases n with
  | zero => rfl
  | succ n =>
    have := ot.first
    rw [first_case (by grind), seg, if_pos h]

theorem at_knot {t : Fin (n+1) → K} (ot : Ordered t) (w : Fin (n+1) → K)
    (i : Fin (n+1)) : linear t w (t i) = w i := by
  induction n with
  | zero =>
    have eq : i=0 := by omega
    rw [eq]; rfl
  | succ n ih =>
    refine Fin.cases (below ot w (by grind)) ?_ i
    intro k
    by_cases z : k = 0
    · rw [z, first_case (by grind), seg_end ot.first]
    have gt := ot (Fin.succ 0) k.succ (Nat.succ_lt_succ (Nat.pos_of_ne_zero (fun p => z (Fin.ext p))))
    rw [tail_case (by grind)]
    exact ih ot.drop (tail w) k

theorem knot {t : Fin (n+1) → K} {u : Fin (m+1) → K} (ot : Ordered t) (ou : Ordered u)
    (w : Fin (n+1) → Fin (m+1) → K) (i : Fin (n+1)) (j : Fin (m+1)) :
    bilinear t u w (t i) (u j) = w i j := by
  rw [bilinear, at_knot ot, at_knot ou]

theorem above {t : Fin (n+1) → K} (ot : Ordered t) (w : Fin (n+1) → K)
    {x : K} (h : t (Fin.last n) ≤ x) : linear t w x = w (Fin.last n) := by
  by_cases eq : x = t (Fin.last n)
  · rw [eq, at_knot ot]
  induction n with
  | zero => rfl
  | succ n ih =>
    have mid : t (Fin.succ 0) ≤ t (Fin.last (n+1)) := by
      cases n with
      | zero => exact Std.IsPreorder.le_refl _
      | succ n =>
        have := ot (Fin.succ 0) (Fin.last (n+2)) (by simp)
        grind
    have q : ¬ x ≤ t (Fin.last (n+1)) := fun e => eq (Std.le_antisymm e h)
    rw [tail_case (fun e => q (Std.le_trans e mid))]
    exact ih ot.drop (tail w) h eq

theorem comparison {t : Fin (n+1) → K} (ot : Ordered t)
    {w v : Fin (n+1) → K} {M : K} (h : ∀ i, Box M (w i - v i)) (x : K) :
    Box M (linear t w x - linear t v x) := by
  induction n with
  | zero => exact h 0
  | succ n ih =>
    by_cases c : x ≤ t (Fin.succ 0)
    · rw [first_case c, first_case c]
      exact seg_diff ot.first c (h 0) (h (Fin.succ 0))
    rw [tail_case c, tail_case c]
    exact ih ot.drop (fun i => h i.succ)

omit [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
private theorem zero_table (t : Fin (n+1) → K) (x : K) :
    linear t (fun _ => 0) x = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    by_cases c : x ≤ t (Fin.succ 0)
    · rw [first_case c, seg]
      split <;> grind
    rw [tail_case c]
    exact ih (tail t)

theorem linear_bound {t : Fin (n+1) → K} (ot : Ordered t) {w : Fin (n+1) → K}
    {M : K} (h : ∀ i, Box M (w i)) (x : K) : Box M (linear t w x) := by
  have p := comparison (w:=w) (v:=fun _ => 0) (M:=M) ot
    (fun i => by rw [show w i - 0 = w i by grind]; exact h i) x
  rw [zero_table, show linear t w x - 0 = linear t w x by grind] at p
  exact p

theorem bound {t : Fin (n+1) → K} {u : Fin (m+1) → K} (ot : Ordered t) (ou : Ordered u)
    {w : Fin (n+1) → Fin (m+1) → K} {M : K} (h : ∀ i j, Box M (w i j)) (x y : K) :
    Box M (bilinear t u w x y) :=
  linear_bound ot (fun i => linear_bound ou (h i) y) x

omit [DecidableLE K] in
private theorem box_equal (a M : K) (h : 0 ≤ M) : Box M (a-a) := by
  rw [show a-a=0 by grind]
  unfold Box
  grind

private theorem lip_ordered {t : Fin (n+1) → K} (ot : Ordered t)
    {w : Fin (n+1) → K} {L x y : K} (adj : Adj t w L) (pos : 0 ≤ L) (hxy : x ≤ y) :
    Box (L*(y-x)) (linear t w y - linear t w x) := by
  induction n generalizing x with
  | zero =>
    change Box (L*(y-x)) (w 0 - w 0)
    exact box_equal _ _ (OrderedRing.mul_nonneg pos (show 0 ≤ y-x by grind))
  | succ n ih =>
    have a : Box (L*(t (Fin.succ 0) - t 0)) (w (Fin.succ 0) - w 0) := adj 0
    by_cases cy : y ≤ t (Fin.succ 0)
    · rw [first_case cy, first_case (Std.le_trans hxy cy)]
      exact seg_bound ot.first a hxy pos
    rw [tail_case cy]
    by_cases cx : x ≤ t (Fin.succ 0)
    · rw [first_case cx]
      have left := seg_bound ot.first a cx pos
      rw [seg_end ot.first] at left
      have right := ih (x:=t (Fin.succ 0)) ot.drop adj.drop (by grind)
      have endpt : linear (tail t) (tail w) (t (Fin.succ 0)) = w (Fin.succ 0) :=
        at_knot ot.drop (tail w) 0
      rw [endpt] at right
      have s := left.add right
      rw [show L*(t (Fin.succ 0)-x)+L*(y-t (Fin.succ 0))=L*(y-x) by grind] at s
      exact s
    rw [tail_case cx]
    exact ih ot.drop adj.drop hxy

def dist (x y : K) := if x ≤ y then y-x else x-y

theorem linear_lip {t : Fin (n+1) → K} (ot : Ordered t)
    {w : Fin (n+1) → K} {L : K} (adj : Adj t w L) (pos : 0 ≤ L) (x y : K) :
    Box (L*dist x y) (linear t w y - linear t w x) := by
  unfold dist
  by_cases h : x ≤ y
  · rw [if_pos h]; exact lip_ordered ot adj pos h
  rw [if_neg h]
  exact (lip_ordered ot adj pos (show y ≤ x by grind)).swap

-- Each column gives x-slopes and each row gives y-slopes. No
-- assumption on cross differences is needed, including at the knots.
theorem lipschitz {t : Fin (n+1) → K} {u : Fin (m+1) → K} (ot : Ordered t) (ou : Ordered u)
    {w : Fin (n+1) → Fin (m+1) → K} {L R : K}
    (cols : ∀ j, Adj t (fun i => w i j) L) (rows : ∀ i, Adj u (w i) R)
    (pl : 0 ≤ L) (pr : 0 ≤ R) (x y x' y' : K) :
    Box (L * dist x x' + R * dist y y')
      (bilinear t u w x' y' - bilinear t u w x y) := by
  have adj : Adj t (fun i => linear u (w i) y) L := by
    intro i
    exact comparison ou (fun j => cols j i) y
  have horiz : Box (L * dist x x') (bilinear t u w x' y - bilinear t u w x y) :=
    linear_lip ot adj pl x x'
  have vert : Box (R * dist y y') (bilinear t u w x' y' - bilinear t u w x' y) :=
    comparison ot (fun i => linear_lip ou (rows i) pr y y') x'
  exact horiz.add vert

theorem table_comparison {t : Fin (n+1) → K} {u : Fin (m+1) → K}
    (ot : Ordered t) (ou : Ordered u)
    {w v : Fin (n+1) → Fin (m+1) → K} {M : K}
    (h : ∀ i j, Box M (w i j - v i j)) (x y : K) :
    Box M (bilinear t u w x y - bilinear t u v x y) :=
  comparison ot (fun i => comparison ou (h i) y) x

section
omit [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem linear_map (t w v : Fin (n+1) → K) (p q x : K) :
    linear t (fun i => p * w i + q * v i) x = p * linear t w x + q * linear t v x := by
  induction n with
  | zero => rfl
  | succ n ih =>
    by_cases c : x ≤ t (Fin.succ 0)
    · simp only [first_case c, seg]
      split <;> grind
    simp only [tail_case c]
    exact ih (tail t) (tail w) (tail v)

theorem bilinear_map (t : Fin (n+1) → K) (u : Fin (m+1) → K)
    (w v : Fin (n+1) → Fin (m+1) → K) (p q x y : K) :
    bilinear t u (fun i j => p * w i j + q * v i j) x y =
      p * bilinear t u w x y + q * bilinear t u v x y := by
  unfold bilinear
  simp only [linear_map]

-- The implementation first interpolates along the first axis, then the
-- second. The opposite nesting in the mathematical definition agrees.
theorem swap_axes (t : Fin (n+1) → K) (u : Fin (m+1) → K)
    (w : Fin (n+1) → Fin (m+1) → K) (x y : K) :
    bilinear t u w x y = bilinear u t (fun j i => w i j) y x := by
  unfold bilinear
  induction n with
  | zero => rfl
  | succ n ih =>
    by_cases c : x ≤ t (Fin.succ 0)
    · simp only [first_case c, seg]
      by_cases d : x ≤ t 0
      · simp only [if_pos d]
      simp only [if_neg d]
      let z := (x-t 0)/(t (Fin.succ 0)-t 0)
      have e : (fun j => w 0 j + z * (w (Fin.succ 0) j - w 0 j)) =
          (fun j => (1-z) * w 0 j + z * w (Fin.succ 0) j) := by
        funext j
        grind
      change linear u (w 0) y + z*(linear u (w (Fin.succ 0)) y - linear u (w 0) y) =
        linear u (fun j => w 0 j + z * (w (Fin.succ 0) j - w 0 j)) y
      rw [e, linear_map]
      grind
    simp only [tail_case c]
    exact ih (tail t) (fun i => w i.succ)
end

end Spline

#print axioms Spline.below
#print axioms Spline.above
#print axioms Spline.knot
#print axioms Spline.bound
#print axioms Spline.lipschitz
#print axioms Spline.table_comparison
#print axioms Spline.bilinear_map
#print axioms Spline.swap_axes
