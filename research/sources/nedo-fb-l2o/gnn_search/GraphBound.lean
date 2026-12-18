import L2O

/-! Symmetrically normalized graph messages in exact arithmetic.
Graph sums run over every index once. A vertex permutation pulls
back both the adjacency and the input. The degree is recomputed.
The main result is message_nonexpansive. It assumes a nonnegative
symmetric adjacency and the ordinary square-root laws at inputs ≥ 1.
Weights and inputs are over an ordered field. No numerical API is used.
-/

open Lean.Grind

namespace GraphBound
variable {K : Type} [Field K] {n m : Nat}

def total (s : List (Fin n)) (f : Fin n → K) : K :=
  s.foldr (fun i z => f i + z) 0

def sum (f : Fin n → K) : K := total (List.finRange n) f

private theorem zero_total (s : List (Fin n)) :
    total s (fun _ => (0 : K)) = 0 := by
  induction s with
  | nil => rfl
  | cons i s ih =>
    change (0 : K) + total s _ = 0
    rw [ih]
    grind

private theorem add_total (s : List (Fin n)) (f g : Fin n → K) :
    total s (fun i => f i + g i) = total s f + total s g := by
  induction s with
  | nil => simp only [total, List.foldr_nil]; grind
  | cons i s ih =>
    change (f i + g i) + total s (fun j => f j + g j) =
      (f i + total s f) + (g i + total s g)
    rw [ih]
    grind

private theorem mul_total (s : List (Fin n)) (f : Fin n → K) (a : K) :
    total s (fun i => f i * a) = total s f * a := by
  induction s with
  | nil => simp only [total, List.foldr_nil]; grind
  | cons i s ih =>
    change f i * a + total s (fun j => f j * a) = (f i + total s f) * a
    rw [ih]
    grind

private theorem commute_total (s : List (Fin n)) (t : List (Fin m))
    (f : Fin n → Fin m → K) :
    total s (fun i => total t (f i)) =
      total t (fun j => total s (fun i => f i j)) := by
  induction s with
  | nil => exact (zero_total t).symm
  | cons i s ih =>
    change total t (f i) + total s (fun a => total t (f a)) =
      total t (fun j => f i j + total s (fun a => f a j))
    rw [ih, add_total]

private theorem all_vertices (i : Fin n) : i ∈ List.finRange n := by
  apply List.mem_iff_getElem.mpr
  refine ⟨i.val, by simp, ?_⟩
  rw [List.getElem_finRange]
  rfl

private theorem distinct_vertices (n : Nat) : (List.finRange n).Nodup := by
  apply List.pairwise_iff_getElem.mpr
  intro i j hi hj hlt he
  rw [List.getElem_finRange, List.getElem_finRange] at he
  have : i = j := congrArg Fin.val he
  omega

theorem sum_reindex (f : Fin n → K) (p q : Fin n → Fin n)
    (qp : ∀ i, q (p i) = i) (pq : ∀ i, p (q i) = i) :
    sum (fun i => f (p i)) = sum f := by
  have nd : ((List.finRange n).map p).Nodup := by
    apply List.pairwise_map.mpr
    apply (distinct_vertices n).imp
    intro i j hij h
    exact hij ((qp i).symm.trans ((congrArg q h).trans (qp j)))
  have perm : ((List.finRange n).map p).Perm (List.finRange n) := by
    apply List.perm_iff_count.mpr
    intro i
    have mem : i ∈ (List.finRange n).map p :=
      List.mem_map.mpr ⟨q i, all_vertices _, pq i⟩
    rw [nd.count, (distinct_vertices n).count, if_pos mem, if_pos (all_vertices i)]
  have he := perm.foldr_eq' (f := fun i z => f i + z)
    (by intros; grind) (0 : K)
  rw [List.foldr_map] at he
  exact he

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

private theorem sum_le {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    sum f ≤ sum g := by
  unfold sum
  induction List.finRange n with
  | nil => exact Std.le_refl _
  | cons i s ih =>
    change f i + total s f ≤ g i + total s g
    have := h i
    grind

-- Local factors r_i need only satisfy degree_i * r_i^2 ≤ 1.
-- This lets us prove the estimate without dividing by a possibly zero degree.
abbrev Matrix (n : Nat) (K : Type) := Fin n → Fin n → K

def degree (A : Matrix n K) (i : Fin n) := sum (A i)

def mul (P : Matrix n K) (x : Fin n → K) (i : Fin n) :=
  sum (fun j => P i j * x j)

def scaled (A : Matrix n K) (r : Fin n → K) (i j : Fin n) :=
  A i j * r i * r j

def normSq (x : Fin n → K) := sum (fun i => (x i)^2)

private theorem cap_square (d r u : K) (cap : d * r^2 ≤ 1) :
    d * (r * u)^2 ≤ u^2 := by
  have h := OrderedRing.mul_le_mul_of_nonneg_right cap
    (show 0 ≤ u^2 from OrderedRing.sq_nonneg)
  grind

-- Weighted Young inequality, summed over all neighbors in row i.
private theorem row_bound (A : Matrix n K) (r x : Fin n → K) (i : Fin n)
    (pos : ∀ j, 0 ≤ A i j) (cap : degree A i * (r i)^2 ≤ 1) :
    (mul (scaled A r) x i)^2 ≤ sum (fun j => A i j * (r j * x j)^2) := by
  let y := mul (scaled A r) x i
  let g := fun j => scaled A r i j * x j
  have term (j : Fin n) :
      g j * (2*y) ≤ A i j * (r i * y)^2 + A i j * (r j * x j)^2 := by
    have h := OrderedRing.mul_nonneg (pos j)
      (show 0 ≤ (r i * y - r j * x j)^2 from OrderedRing.sq_nonneg)
    unfold g scaled
    grind
  have upper := sum_le term
  unfold sum at upper
  rw [mul_total, add_total, mul_total] at upper
  change y * (2*y) ≤ degree A i * (r i * y)^2 +
    sum (fun j => A i j * (r j * x j)^2) at upper
  have bd := cap_square _ _ y cap
  change y^2 ≤ _
  grind

-- Swapping the two indices converts the squared neighbor charges back
-- into a degree factor at the source, by symmetry of the original weights.
theorem scaled_nonexpansive (A : Matrix n K) (r : Fin n → K)
    (pos : ∀ i j, 0 ≤ A i j) (sym : ∀ i j, A i j = A j i)
    (cap : ∀ i, degree A i * (r i)^2 ≤ 1) (x : Fin n → K) :
    normSq (mul (scaled A r) x) ≤ normSq x := by
  apply Std.le_trans (sum_le (fun i => row_bound A r x i (pos i) (cap i)))
  have swap := commute_total (List.finRange n) (List.finRange n)
    (fun i j => A i j * (r j * x j)^2)
  change sum (fun i => sum (fun j => A i j * (r j * x j)^2)) =
    sum (fun j => sum (fun i => A i j * (r j * x j)^2)) at swap
  rw [swap]
  apply sum_le
  intro j
  change sum (fun i => A i j * (r j * x j)^2) ≤ (x j)^2
  have column : (fun i => A i j) = A j := funext (fun i => sym i j)
  unfold sum
  rw [mul_total, column]
  exact cap_square _ _ (x j) (cap j)

variable [DecidableLT K]

-- The template clips each degree from below at 1. 'root' is the supplied
-- square-root function. Only its square on arguments ≥ 1 is needed here.
def clip (d : K) := if d < 1 then 1 else d

def invRoot (root : K → K) (A : Matrix n K) (i : Fin n) :=
  (root (clip (degree A i)))⁻¹

def normalized (root : K → K) (A : Matrix n K) : Matrix n K :=
  scaled A (invRoot root A)

private theorem normalizer_bound (root : K → K) (sq : ∀ d, 1 ≤ d → (root d)^2 = d)
    (d : K) : d * ((root (clip d))⁻¹)^2 ≤ 1 := by
  have ge : 1 ≤ clip d := by unfold clip; split <;> grind
  have le : d ≤ clip d := by unfold clip; split <;> grind
  have hs := sq _ ge
  have ne : root (clip d) ≠ 0 := by grind
  have cancel := Field.mul_inv_cancel ne
  have eq : clip d * ((root (clip d))⁻¹)^2 = 1 := by
    have identity (a b : K) : a^2 * b^2 = (a*b)^2 := by grind
    calc
      _ = (root (clip d))^2 * ((root (clip d))⁻¹)^2 := by rw [hs]
      _ = (root (clip d) * (root (clip d))⁻¹)^2 := identity _ _
      _ = 1 := by rw [cancel]; grind
  have h := OrderedRing.mul_le_mul_of_nonneg_right le
    (show 0 ≤ ((root (clip d))⁻¹)^2 from OrderedRing.sq_nonneg)
  rwa [eq] at h

theorem nonexpansive (root : K → K) (sq : ∀ d, 1 ≤ d → (root d)^2 = d)
    (A : Matrix n K) (pos : ∀ i j, 0 ≤ A i j) (sym : ∀ i j, A i j = A j i)
    (x : Fin n → K) : normSq (mul (normalized root A) x) ≤ normSq x :=
  scaled_nonexpansive A _ pos sym (fun i => normalizer_bound root sq (degree A i)) x

-- This is the single square root in template.txt. For a nonnegative
-- square root it agrees with the product of the two local inverse roots.
def P (root : K → K) (A : Matrix n K) (i j : Fin n) :=
  A i j / root (clip (degree A i) * clip (degree A j))

omit [DecidableLT K] in
private theorem root_product (root : K → K)
    (sq : ∀ d, 1 ≤ d → (root d)^2 = d) (nn : ∀ d, 1 ≤ d → 0 ≤ root d)
    (a b : K) (ha : 1 ≤ a) (hb : 1 ≤ b) :
    (root (a*b))⁻¹ = (root a)⁻¹ * (root b)⁻¹ := by
  have hab : 1 ≤ a*b := by
    have := OrderedRing.mul_le_mul_of_nonneg_left hb (show 0 ≤ a by grind)
    grind
  have hs := sq _ hab
  have sa := sq a ha
  have sb := sq b hb
  have pos := nn _ hab
  have pos' := OrderedRing.mul_nonneg (nn a ha) (nn b hb)
  have identity (u v : K) : (u*v)^2 = u^2 * v^2 := by grind
  have prod : (root a * root b)^2 = a*b := by rw [identity, sa, sb]
  have nc : root (a*b) ≠ 0 := by grind
  have strict : 0 < root (a*b) := by grind
  have eq : root (a*b) = root a * root b := by
    have diff : (root (a*b) - root a * root b) *
        (root (a*b) + root a * root b) = 0 := by grind
    have ne : root (a*b) + root a * root b ≠ 0 := by grind
    have inv := Field.mul_inv_cancel ne
    grind
  have na : root a ≠ 0 := by grind
  have nb : root b ≠ 0 := by grind
  have ca := Field.mul_inv_cancel na
  have cb := Field.mul_inv_cancel nb
  have cc := Field.mul_inv_cancel nc
  grind

theorem matrix_eq (root : K → K)
    (sq : ∀ d, 1 ≤ d → (root d)^2 = d) (nn : ∀ d, 1 ≤ d → 0 ≤ root d)
    (A : Matrix n K) : P root A = normalized root A := by
  have ge (u : K) : 1 ≤ clip u := by unfold clip; split <;> grind
  funext i j
  unfold P normalized scaled invRoot
  rw [Field.div_eq_mul_inv, root_product root sq nn _ _ (ge _) (ge _)]
  grind

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
  [DecidableLT K] in
theorem mul_sub (M : Matrix n K) (x y : Fin n → K) (i : Fin n) :
    mul M x i - mul M y i = mul M (fun j => x j - y j) i := by
  let f := fun j => M i j * (x j - y j)
  let g := fun j => M i j * y j
  have h : (fun j => M i j * x j) = (fun j => f j + g j) := by
    funext j
    unfold f g
    grind
  unfold mul sum
  rw [h, add_total]
  change total _ f + total _ g - total _ g = total _ f
  grind

def message (root : K → K) (A : Matrix n K) (x : Fin n → Fin m → K)
    (i : Fin n) (c : Fin m) := mul (P root A) (fun j => x j c) i

def distanceSq (x y : Fin n → Fin m → K) :=
  sum (fun c => normSq (fun i => x i c - y i c))

theorem message_nonexpansive (root : K → K)
    (sq : ∀ d, 1 ≤ d → (root d)^2 = d) (nn : ∀ d, 1 ≤ d → 0 ≤ root d)
    (A : Matrix n K) (pos : ∀ i j, 0 ≤ A i j) (sym : ∀ i j, A i j = A j i)
    (x y : Fin n → Fin m → K) :
    distanceSq (message root A x) (message root A y) ≤ distanceSq x y := by
  unfold distanceSq message
  apply sum_le
  intro c
  simp only [mul_sub, matrix_eq root sq nn A]
  exact nonexpansive root sq A pos sym (fun i => x i c - y i c)

-- The inverse maps p,q are arbitrary. Relabeling the graph changes the
-- degree array by the same permutation. No fixed-degree assumption is used.
section Permutation
omit [LE K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

def reindex (A : Matrix n K) (p : Fin n → Fin n) : Matrix n K :=
  fun i j => A (p i) (p j)

omit [LT K] [DecidableLT K] in
theorem degree_reindex (A : Matrix n K) (p q : Fin n → Fin n)
    (qp : ∀ i, q (p i) = i) (pq : ∀ i, p (q i) = i) (i : Fin n) :
    degree (reindex A p) i = degree A (p i) :=
  sum_reindex (A (p i)) p q qp pq

theorem P_reindex (root : K → K) (A : Matrix n K) (p q : Fin n → Fin n)
    (qp : ∀ i, q (p i) = i) (pq : ∀ i, p (q i) = i) :
    P root (reindex A p) = reindex (P root A) p := by
  funext i j
  unfold P
  rw [degree_reindex A p q qp pq i, degree_reindex A p q qp pq j]
  rfl

theorem message_equivariant (root : K → K) (A : Matrix n K)
    (p q : Fin n → Fin n) (qp : ∀ i, q (p i) = i) (pq : ∀ i, p (q i) = i)
    (x : Fin n → Fin m → K) :
    message root (reindex A p) (fun i => x (p i)) =
      fun i => message root A x (p i) := by
  funext i c
  unfold message
  rw [P_reindex root A p q qp pq]
  exact sum_reindex (fun j => P root A (p i) j * x j c) p q qp pq

theorem P_symmetric (root : K → K) (A : Matrix n K)
    (sym : ∀ i j, A i j = A j i) (i j : Fin n) :
    P root A i j = P root A j i := by
  unfold P
  rw [sym i j, CommSemiring.mul_comm (clip (degree A i))]

theorem message_isolated (root : K → K) (A : Matrix n K) (i : Fin n)
    (empty : ∀ j, A i j = 0) (x : Fin n → Fin m → K) (c : Fin m) :
    message root A x i c = 0 := by
  unfold message mul P sum
  simp only [empty, Field.div_eq_mul_inv, Semiring.zero_mul]
  exact zero_total _
end Permutation

-- Reverse propagation through this fixed linear graph map uses exactly
-- the same map. The same Euclidean bound therefore applies in reverse.
omit [LE K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem self_adjoint (root : K → K) (A : Matrix n K)
    (sym : ∀ i j, A i j = A j i) (x y : Fin n → K) :
    sum (fun i => mul (P root A) x i * y i) =
      sum (fun j => mul (P root A) y j * x j) := by
  unfold mul sum
  simp only [← mul_total]
  rw [commute_total]
  apply congrArg (total (List.finRange n))
  funext j
  apply congrArg (total (List.finRange n))
  funext i
  rw [P_symmetric root A sym i j]
  grind

end GraphBound

#print axioms GraphBound.message_nonexpansive
#print axioms GraphBound.message_equivariant
#print axioms GraphBound.message_isolated
#print axioms GraphBound.self_adjoint
