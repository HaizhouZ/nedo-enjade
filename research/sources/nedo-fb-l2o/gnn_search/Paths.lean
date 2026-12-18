import GraphBound

/-! Fixed-history response for the three paths in local2/review2.
All quantities are in normalized coordinates. The direct channels on
the free vertices are mixed using probability vectors f_i. Material
and spatial dimensions are arbitrary (both are 3 in the candidate).
-/
open Lean.Grind GraphBound

namespace Paths

variable {K : Type} [Field K] {n m r : Nat}

abbrev Signal (n m : Nat) (K : Type) := Fin n → Fin m → K

def energy (x : Signal n m K) := sum (fun c => normSq (fun i => x i c))

def diff (x y : Signal n m K) := fun i c => x i c - y i c

def act (M : Matrix n K) (x : Signal n m K) : Signal n m K :=
  fun i c => mul M (fun j => x j c) i

def diag (d : Fin n → K) (x : Signal n m K) : Signal n m K :=
  fun i c => d i * x i c

def mix (p a : Fin r → K) := sum (fun j => p j * a j)

def vertex (f : Signal n r K) (a : Fin r → K) := fun i => mix (f i) a

def edge (f : Signal n r K) (B : Matrix r K) (i j : Fin n) :=
  mix (f i) (fun k => mix (f j) (B k))

def weighted (M : Matrix n K) (f : Signal n r K) (B : Matrix r K) :=
  fun i j => M i j * edge f B i j

def output (M : Matrix n K) (f : Signal n r K)
    (a : Fin r → K) (B : Matrix r K) (c : Fin r → K)
    (x z v : Signal n m K) : Signal n m K :=
  fun i k => diag (vertex f a) x i k +
    act (weighted M f B) z i k + act M (act M (diag (vertex f c) v)) i k

private theorem sum_add (f g : Fin n → K) :
    sum (fun i => f i + g i) = sum f + sum g := by
  unfold sum
  induction List.finRange n with
  | nil => simp only [total, List.foldr_nil]; grind
  | cons i s ih =>
    change (f i + g i) + total s (fun j => f j + g j) =
      (f i + total s f) + (g i + total s g)
    rw [ih]
    grind

private theorem sum_mul (d : K) (f : Fin n → K) :
    sum (fun i => d * f i) = d * sum f := by
  unfold sum
  induction List.finRange n with
  | nil => simp only [total, List.foldr_nil]; grind
  | cons i s ih =>
    change d * f i + total s (fun j => d * f j) = d * (f i + total s f)
    rw [ih]
    grind

private theorem sum_const_right (f : Fin n → K) (d : K) :
    sum (fun i => f i * d) = sum f * d := by
  have h : (fun i => f i * d) = (fun i => d * f i) := by funext i; grind
  rw [h, sum_mul]
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

private theorem sum_mono {f g : Fin n → K} (le : ∀ i, f i ≤ g i) :
    sum f ≤ sum g := by
  unfold sum
  induction List.finRange n with
  | nil => exact Std.le_refl _
  | cons i s ih =>
    change f i + total s f ≤ g i + total s g
    have := le i
    grind

def Box (l h x : K) := l ≤ x ∧ x ≤ h

structure Simplex (f : Signal n r K) : Prop where
  pos : ∀ i j, 0 ≤ f i j
  mass : ∀ i, sum (f i) = 1

structure Weights (a : Fin r → K) (B : Matrix r K) (c : Fin r → K) : Prop where
  own : ∀ k, Box (-(1/48)) (1/48) (a k - 1/12)
  one : ∀ k l, Box (-(1/96)) (1/96) (B k l)
  two : ∀ k, Box (-(1/96)) (1/96) (c k)

theorem mix_box {p a : Fin r → K} {l h : K}
    (pos : ∀ k, 0 ≤ p k) (mass : sum p = 1) (b : ∀ k, Box l h (a k)) :
    Box l h (mix p a) := by
  have lo := sum_mono (fun k => OrderedRing.mul_le_mul_of_nonneg_left (b k).1 (pos k))
  have hi := sum_mono (fun k => OrderedRing.mul_le_mul_of_nonneg_left (b k).2 (pos k))
  rw [sum_const_right p l, mass, Semiring.one_mul] at lo
  rw [sum_const_right p h, mass, Semiring.one_mul] at hi
  exact ⟨lo, hi⟩

theorem coefficients {f : Signal n r K} {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c) :
    (∀ i, Box (-1) 1 (48 * (vertex f a i - 1/12))) ∧
    (∀ i j, Box (-1) 1 (96 * edge f B i j)) ∧
    (∀ i, Box (-1) 1 (96 * vertex f c i)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro i
    have bd := mix_box (l := 1/12-1/48) (h := 1/12+1/48) (a := a)
      (hf.pos i) (hf.mass i) (fun k => by
        have hk := w.own k
        unfold Box at *
        grind)
    change Box _ _ (48 * (mix (f i) a - 1/12))
    unfold Box at *
    grind
  · intro i j
    have inner (k : Fin r) := mix_box (hf.pos j) (hf.mass j) (w.one k)
    have bd := mix_box (hf.pos i) (hf.mass i) inner
    unfold edge Box at *
    grind
  · intro i
    have bd := mix_box (hf.pos i) (hf.mass i) w.two
    unfold vertex Box at *
    grind

private theorem box_product {a b s t : K} (p : Box (-s) s a) (q : Box (-t) t b) :
    Box (-(s*t)) (s*t) (a*b) := by
  unfold Box at *
  have h1 := OrderedRing.mul_nonneg (show 0 ≤ s-a by grind) (show 0 ≤ t-b by grind)
  have h2 := OrderedRing.mul_nonneg (show 0 ≤ s+a by grind) (show 0 ≤ t+b by grind)
  have h3 := OrderedRing.mul_nonneg (show 0 ≤ s-a by grind) (show 0 ≤ t+b by grind)
  have h4 := OrderedRing.mul_nonneg (show 0 ≤ s+a by grind) (show 0 ≤ t-b by grind)
  grind

private theorem square_bound {a b : K} (h : Box (-b) b a) : a^2 ≤ b^2 := by
  unfold Box at h
  have := OrderedRing.mul_nonneg (show 0 ≤ b-a by grind) (show 0 ≤ b+a by grind)
  grind

-- Componentwise comparison can be summed twice over vertices and channels.
private theorem energy_le {x y : Signal n m K} {d : K}
    (bd : ∀ i k, d * (x i k)^2 ≤ (y i k)^2) : d * energy x ≤ energy y := by
  unfold energy
  rw [← sum_mul]
  apply sum_mono
  intro k
  unfold normSq
  rw [← sum_mul]
  exact sum_mono (fun i => bd i k)

theorem diagonal_bound (d : K) (u : Fin n → K) (x : Signal n m K)
    (bd : ∀ i, Box (-1) 1 (d * u i)) : d^2 * energy (diag u x) ≤ energy x := by
  apply energy_le
  intro i k
  have hi := square_bound (bd i)
  have h := OrderedRing.mul_le_mul_of_nonneg_right hi
    (show 0 ≤ (x i k)^2 from OrderedRing.sq_nonneg)
  unfold diag
  grind

variable [DecidableLT K]

private def magnitude (a : K) := if a < 0 then -a else a

private theorem abs_bound (a : K) : Box (-(magnitude a)) (magnitude a) a := by
  unfold Box magnitude
  split <;> grind

omit [LE K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
private theorem abs_energy (x : Signal n m K) :
    energy (fun i k => magnitude (x i k)) = energy x := by
  have eq (a : K) : (magnitude a)^2 = a^2 := by
    unfold magnitude
    split <;> grind
  simp only [energy, normSq, eq]

-- A possibly signed, nonsymmetric edge modifier is dominated by P applied to
-- the absolute values of its input. No symmetry of B or weighted M is needed.
private theorem edge_dominated (M : Matrix n K) (f : Signal n r K) (B : Matrix r K)
    (pos : ∀ i j, 0 ≤ M i j) (bd : ∀ i j, Box (-1) 1 (96 * edge f B i j))
    (x : Fin n → K) (i : Fin n) :
    (9216 : K) * (mul (weighted M f B) x i)^2 ≤
      (mul M (fun j => magnitude (x j)) i)^2 := by
  let y := fun j => M i j * magnitude (x j)
  let u := fun j => weighted M f B i j * x j
  have term (j : Fin n) : Box ((-1)*y j) (y j) (96 * u j) := by
    have h := box_product (bd i j) (abs_bound (x j))
    have lo := OrderedRing.mul_le_mul_of_nonneg_left h.1 (pos i j)
    have hi := OrderedRing.mul_le_mul_of_nonneg_left h.2 (pos i j)
    unfold Box y u weighted
    grind
  have lo := sum_mono (fun j => (term j).1)
  have hi := sum_mono (fun j => (term j).2)
  rw [sum_mul, sum_mul] at lo
  rw [sum_mul] at hi
  have sq := square_bound (show Box (-(sum y)) (sum y) (96 * sum u) by
    unfold Box
    grind)
  change 9216 * (sum u)^2 ≤ (sum y)^2
  grind

structure Graph (n : Nat) (K : Type) [Field K] [LE K] where
  A : Matrix n K
  root : K → K
  pos : ∀ i j, 0 ≤ A i j
  sym : ∀ i j, A i j = A j i
  sq : ∀ d, 1 ≤ d → (root d)^2 = d
  nn : ∀ d, 1 ≤ d → 0 ≤ root d

def Graph.matrix (G : Graph n K) := P G.root G.A

theorem Graph.nonneg (G : Graph n K) (i j : Fin n) : 0 ≤ G.matrix i j := by
  have root_ok (d : K) : 0 ≤ (G.root (clip d))⁻¹ := by
    have ge : 1 ≤ clip d := by unfold clip; split <;> grind
    have sq := G.sq _ ge
    have inv := Field.mul_inv_cancel (show G.root (clip d) ≠ 0 by grind)
    have eq : G.root (clip d) * ((G.root (clip d))⁻¹)^2 = (G.root (clip d))⁻¹ := by grind
    have h := OrderedRing.mul_nonneg (G.nn _ ge)
      (show 0 ≤ ((G.root (clip d))⁻¹)^2 from OrderedRing.sq_nonneg)
    rwa [eq] at h
  unfold Graph.matrix
  rw [matrix_eq G.root G.sq G.nn]
  exact OrderedRing.mul_nonneg
    (OrderedRing.mul_nonneg (G.pos i j) (root_ok _)) (root_ok _)

theorem Graph.contract (G : Graph n K) (x : Signal n m K) :
    energy (act G.matrix x) ≤ energy x := by
  unfold Graph.matrix
  rw [matrix_eq G.root G.sq G.nn]
  apply sum_mono
  intro k
  exact GraphBound.nonexpansive G.root G.sq G.A G.pos G.sym (fun i => x i k)

theorem one_hop (G : Graph n K) (f : Signal n r K) (B : Matrix r K)
    (bd : ∀ i j, Box (-1) 1 (96 * edge f B i j)) (z : Signal n m K) :
    9216 * energy (act (weighted G.matrix f B) z) ≤ energy z := by
  let t := fun i k => magnitude (z i k)
  have h : 9216 * energy (act (weighted G.matrix f B) z) ≤ energy (act G.matrix t) :=
    energy_le (fun i k => edge_dominated G.matrix f B G.nonneg bd (fun j => z j k) i)
  have p := G.contract t
  have e : energy t = energy z := abs_energy z
  rw [e] at p
  exact Std.le_trans h p

theorem two_hop (G : Graph n K) (u : Fin n → K)
    (bd : ∀ i, Box (-1) 1 (96 * u i)) (v : Signal n m K) :
    9216 * energy (act G.matrix (act G.matrix (diag u v))) ≤ energy v := by
  have h := diagonal_bound 96 u v bd
  have p := G.contract (diag u v)
  have p' := G.contract (act G.matrix (diag u v))
  grind

omit [DecidableLT K] in
private theorem three_squares (u v w : K) :
    2304 * (u + v + w)^2 ≤ 4608 * u^2 + 9216 * v^2 + 9216 * w^2 := by
  have h1 : 0 ≤ (u-v-w)^2 := OrderedRing.sq_nonneg
  have h2 : 0 ≤ (v-w)^2 := OrderedRing.sq_nonneg
  grind

def join (l e t : Signal n m K) := fun i k => l i k + e i k + t i k

omit [DecidableLT K] in
theorem join_bound (l e t : Signal n m K) :
    2304 * energy (join l e t) ≤
      4608 * energy l + 9216 * energy e + 9216 * energy t := by
  unfold energy
  rw [← sum_mul, ← sum_mul, ← sum_mul, ← sum_mul, ← sum_add, ← sum_add]
  apply sum_mono
  intro k
  unfold normSq
  rw [← sum_mul, ← sum_mul, ← sum_mul, ← sum_mul, ← sum_add, ← sum_add]
  apply sum_mono
  intro i
  exact three_squares (l i k) (e i k) (t i k)

-- Three independent path estimates. The history condition concerns z and v
-- before propagation. No constraint is assumed on the output of the GNN.
theorem paths_bound (G : Graph n K) {f : Signal n r K}
    {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c) (x z v : Signal n m K)
    (hz : energy z ≤ energy x) (hv : energy v ≤ energy x) :
    576 * energy (join (diag (fun i => vertex f a i - 1/12) x)
        (act (weighted G.matrix f B) z)
        (act G.matrix (act G.matrix (diag (vertex f c) v)))) ≤ energy x := by
  obtain ⟨ha, hb, hc⟩ := coefficients hf w
  have own := diagonal_bound 48 (fun i => vertex f a i - 1/12) x ha
  have edge1 := one_hop G f B hb z
  have edge2 := two_hop G _ hc v
  have all := join_bound (diag (fun i => vertex f a i - 1/12) x)
    (act (weighted G.matrix f B) z)
    (act G.matrix (act G.matrix (diag (vertex f c) v)))
  grind

-- Use exact linearity of all three paths in the signals at fixed weights.
section Algebra
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] [DecidableLT K]

theorem act_diff (M : Matrix n K) (x y : Signal n m K) :
    diff (act M x) (act M y) = act M (diff x y) := by
  funext i k
  exact GraphBound.mul_sub M (fun j => x j k) (fun j => y j k) i

theorem diag_diff (u : Fin n → K) (x y : Signal n m K) :
    diff (diag u x) (diag u y) = diag u (diff x y) := by
  funext i k
  unfold diff diag
  grind

def residual (y y' x x' : Signal n m K) :=
  fun i k => (y i k - y' i k) - (x i k - x' i k) / 12

theorem residual_eq (M : Matrix n K) (f : Signal n r K)
    (a : Fin r → K) (B : Matrix r K) (c : Fin r → K)
    (x x' z z' v v' : Signal n m K) :
    residual (output M f a B c x z v) (output M f a B c x' z' v') x x' =
    join (diag (fun i => vertex f a i - 1/12) (diff x x'))
      (act (weighted M f B) (diff z z'))
      (act M (act M (diag (vertex f c) (diff v v')))) := by
  rw [← diag_diff (vertex f c), ← act_diff M, ← act_diff M,
    ← act_diff (weighted M f B)]
  funext i k
  unfold residual output join diff diag
  simp only [Field.div_eq_mul_inv]
  grind
end Algebra

theorem response_bound (G : Graph n K)
    {f : Signal n r K} {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c) (x x' z z' v v' : Signal n m K)
    (hz : distanceSq z z' ≤ distanceSq x x')
    (hv : distanceSq v v' ≤ distanceSq x x') :
    576 * energy (residual (output G.matrix f a B c x z v)
      (output G.matrix f a B c x' z' v') x x') ≤ distanceSq x x' := by
  rw [residual_eq]
  exact paths_bound G hf w (diff x x') (diff z z') (diff v v') hz hv

-- A fixed-history activation only has to be nonexpansive in its first
-- argument. Averaging it with x preserves that property by a square identity.
def average (x u : Signal n m K) := fun i k => (x i k + u i k) / 2

omit [DecidableLT K] in
private theorem average_sq (a b c d : K) :
    2 * ((a+b)/2 - (c+d)/2)^2 ≤ (a-c)^2 + (b-d)^2 := by
  have identity (r s t : K) (ht : 2*t = r+s) : 2*t^2 ≤ r^2+s^2 := by
    have h : 0 ≤ (r-s)^2 := OrderedRing.sq_nonneg
    have eq : 2*(r^2+s^2) - 4*t^2 = (r-s)^2 := by
      calc
        _ = 2*(r^2+s^2) - (2*t)^2 := by grind
        _ = (r-s)^2 := by rw [ht]; grind
    rw [← eq] at h
    grind
  apply identity
  have inv := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
  simp only [Field.div_eq_mul_inv]
  grind

omit [DecidableLT K] in
theorem average_nonexpansive (x x' u u' : Signal n m K)
    (h : distanceSq u u' ≤ distanceSq x x') :
    distanceSq (average x u) (average x' u') ≤ distanceSq x x' := by
  have step : 2 * distanceSq (average x u) (average x' u') ≤
      distanceSq x x' + distanceSq u u' := by
    unfold distanceSq
    rw [← sum_mul, ← sum_add]
    apply sum_mono
    intro k
    unfold normSq
    rw [← sum_mul, ← sum_add]
    apply sum_mono
    intro i
    exact average_sq (x i k) (u i k) (x' i k) (u' i k)
  grind

def local2 (G : Graph n K) (f : Signal n r K)
    (a : Fin r → K) (B : Matrix r K) (c : Fin r → K)
    (fuse : Signal n m K → Signal n m K → Signal n m K)
    (x s h : Signal n m K) :=
  output G.matrix f a B c x (average x (fuse x s)) (average x (fuse x h))

-- x is the current normalized force, s the normalized previous displacement,
-- h the normalized previous force. Swapping s and h gives the other variant.
theorem fixed_history (G : Graph n K)
    {f : Signal n r K} {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c)
    (fuse : Signal n m K → Signal n m K → Signal n m K)
    (lip : ∀ x x' u, distanceSq (fuse x u) (fuse x' u) ≤ distanceSq x x')
    (x x' s h : Signal n m K) :
    576 * energy (residual (local2 G f a B c fuse x s h)
      (local2 G f a B c fuse x' s h) x x') ≤ distanceSq x x' := by
  exact response_bound G hf w x x' _ _ _ _
    (average_nonexpansive _ _ _ _ (lip x x' s))
    (average_nonexpansive _ _ _ _ (lip x x' h))

end Paths

#print axioms Paths.coefficients
#print axioms Paths.one_hop
#print axioms Paths.two_hop
#print axioms Paths.response_bound
#print axioms Paths.fixed_history
