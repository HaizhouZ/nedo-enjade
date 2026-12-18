import Std

/-! A finite bound on the number of independent differential observations.
The only scalar assumptions are the field laws. The proof eliminates one
column and one row at a time, including the empty cases. It does not
assume a rank theorem or a factorization of the matrix. -/
open Lean.Grind
namespace CapacityRank

variable {K : Type u} [Field K] {m n p r : Nat}

def dot (u v : Fin n → K) :=
  (List.finRange n).foldr (fun j acc => u j * v j + acc) 0

def IndependentColumns (A : Fin m → Fin n → K) : Prop :=
  ∀ c : Fin n → K, (∀ i, dot (A i) c = 0) → ∀ j, c j = 0

private def tail (u : Fin (n+1) → K) := fun j : Fin n => u j.succ
private def prepend (a : K) (v : Fin n → K) : Fin (n+1) → K := Fin.cases a v

private theorem dot_prepend (u : Fin (n+1) → K) (a : K) (v : Fin n → K) :
    dot u (prepend a v) = u 0 * a + dot (tail u) v := by
  unfold dot prepend tail
  rw [List.finRange_succ, List.foldr_cons, List.foldr_map]
  simp only [Fin.cases_zero, Fin.cases_succ]

private theorem dot_zero (u : Fin n → K) : dot u (fun _ => 0) = 0 := by
  unfold dot
  induction List.finRange n with
  | nil => rfl
  | cons i l ih =>
    rw [List.foldr_cons, ih, Semiring.mul_zero]
    grind

private theorem dot_sub (x y v : Fin n → K) (a : K) :
    dot (fun j => x j - a * y j) v = dot x v - a * dot y v := by
  unfold dot
  induction List.finRange n with
  | nil => simp only [List.foldr_nil]; grind
  | cons i l ih =>
    simp only [List.foldr_cons]
    rw [ih]
    grind

-- The first column of an independent list contains a pivot.
private theorem pivot_exists (A : Fin m → Fin (n+1) → K)
    (h : IndependentColumns A) : ∃ i, A i 0 ≠ 0 := by
  by_cases yes : ∃ i, A i 0 ≠ 0
  · exact yes
  have none (i : Fin m) : A i 0 = 0 := by
    by_cases eq : A i 0 = 0
    · exact eq
    exact False.elim (yes ⟨i, eq⟩)
  have hz (i : Fin m) : dot (A i) (prepend 1 (fun _ => 0)) = 0 := by
    rw [dot_prepend, dot_zero, none]
    grind
  have bad := h _ hz 0
  exact False.elim (Field.zero_ne_one bad.symm)

private def swapFirst (a i : Fin (m+1)) :=
  if i = 0 then a else if i = a then 0 else i

private theorem swap_twice (a i : Fin (m+1)) :
    swapFirst a (swapFirst a i) = i := by
  unfold swapFirst
  split <;> split <;> grind

private theorem pivot_first (A : Fin (m+1) → Fin (n+1) → K)
    (h : IndependentColumns A) :
    ∃ B : Fin (m+1) → Fin (n+1) → K, IndependentColumns B ∧ B 0 0 ≠ 0 := by
  obtain ⟨a, ha⟩ := pivot_exists A h
  refine ⟨fun i => A (swapFirst a i), ?_, ha⟩
  intro c hc
  apply h c
  intro i
  have he : dot (A (swapFirst a (swapFirst a i))) c = 0 := hc (swapFirst a i)
  rwa [swap_twice] at he

-- Subtract row i's first coefficient divided by the pivot times row 0.
-- A dependence of the remaining columns would lift to one of the originals.
private def reduce (A : Fin (m+1) → Fin (n+1) → K) (i : Fin m) (j : Fin n) :=
  A i.succ j.succ - (A i.succ 0 / A 0 0) * A 0 j.succ

private theorem eliminate (A : Fin (m+1) → Fin (n+1) → K)
    (h : IndependentColumns A) (pivot : A 0 0 ≠ 0) :
    IndependentColumns (reduce A) := by
  intro c hc
  let a := -(dot (tail (A 0)) c / A 0 0)
  have lift : ∀ i, dot (A i) (prepend a c) = 0 := by
    intro i
    refine Fin.cases ?_ (fun j => ?_) i
    · rw [dot_prepend]
      have := Field.mul_inv_cancel pivot
      unfold a
      rw [Field.div_eq_mul_inv]
      grind
    · have row :
          dot (fun k => tail (A j.succ) k - (A j.succ 0 / A 0 0) * tail (A 0) k) c = 0 :=
        hc j
      rw [dot_sub, Field.div_eq_mul_inv] at row
      rw [dot_prepend]
      unfold a
      rw [Field.div_eq_mul_inv]
      grind
  intro j
  exact h _ lift j.succ

theorem columns_le_rows (A : Fin m → Fin n → K) (h : IndependentColumns A) :
    n ≤ m := by
  induction n generalizing m with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    cases m with
    | zero =>
      obtain ⟨i, _⟩ := pivot_exists A h
      exact Fin.elim0 i
    | succ m =>
      obtain ⟨B, hb, pvt⟩ := pivot_first A h
      exact Nat.succ_le_succ (ih _ (eliminate B hb pvt))

-- The observation domain may be infinite. Each row is the ordinary
-- differential of one scalar observation with respect to p parameters.
-- The matrix theorem itself requires no differentiability assumptions.
theorem selected_rows_le {ι : Type v} (J : ι → Fin p → K) (select : Fin r → ι)
    (h : IndependentColumns (fun k i => J (select i) k)) : r ≤ p :=
  columns_le_rows _ h

theorem selected_columns_le {ι : Type v} (A : Fin p → ι → K) (select : Fin r → ι)
    (h : IndependentColumns (fun k i => A k (select i))) : r ≤ p :=
  columns_le_rows _ h

theorem official_bound {ι : Type v} (J : ι → Fin 113574 → K) (select : Fin r → ι)
    (h : IndependentColumns (fun k i => J (select i) k)) : r ≤ 113574 :=
  selected_rows_le J select h

private theorem dot_split (x y : Fin (n+1) → K) :
    dot x y = x 0 * y 0 + dot (tail x) (tail y) := by
  unfold dot tail
  rw [List.finRange_succ, List.foldr_cons, List.foldr_map]

private theorem dot_symm (x y : Fin n → K) : dot x y = dot y x := by
  unfold dot
  induction List.finRange n with
  | nil => rfl
  | cons i l ih => simp only [List.foldr_cons]; rw [ih]; grind

private theorem nondegenerate (c : Fin n → K) (h : ∀ v, dot v c = 0) :
    ∀ j, c j = 0 := by
  induction n with
  | zero => exact fun j => Fin.elim0 j
  | succ n ih =>
    have h0 := h (prepend 1 (fun _ => 0))
    rw [dot_symm, dot_prepend, dot_zero] at h0
    have ht (v : Fin n → K) : dot v (tail c) = 0 := by
      have eq := h (prepend 0 v)
      rw [dot_symm, dot_prepend, dot_symm (tail c)] at eq
      grind
    exact Fin.cases (by grind) (ih _ ht)

private theorem dot_axpy (x y z : Fin n → K) (a : K) :
    dot (fun i => x i * a + y i) z = dot x z * a + dot y z := by
  unfold dot
  induction List.finRange n with
  | nil => simp only [List.foldr_nil]; grind
  | cons i l ih => simp only [List.foldr_cons]; rw [ih]; grind

-- Rearrange two finite sums: cᵀ(A v) = (Aᵀ c)ᵀ v.
theorem transpose_dot (A : Fin r → Fin p → K) (v : Fin p → K) (c : Fin r → K) :
    dot (fun j => dot (A j) v) c = dot (fun k => dot (fun j => A j k) c) v := by
  induction r with
  | zero =>
    change (0:K) = dot (fun _ => 0) v
    rw [dot_symm, dot_zero]
  | succ r ih =>
    let sub := fun j : Fin r => A j.succ
    have e : (fun k => dot (fun j => A j k) c) =
        (fun k => A 0 k * c 0 + dot (fun j => sub j k) (tail c)) := by
      funext k
      exact dot_split _ _
    rw [dot_split _ c, e, dot_axpy]
    change dot (A 0) v * c 0 + dot (fun i => dot (sub i) v) (tail c) = _
    rw [ih sub (tail c)]

-- This second interface uses arbitrary, simultaneously prescribed scalar
-- changes. The witness v must be shared by all observations.
theorem onto_independent (A : Fin r → Fin p → K)
    (onto : ∀ t : Fin r → K, ∃ v : Fin p → K, ∀ i, dot (A i) v = t i) :
    IndependentColumns (fun k i => A i k) := by
  intro c h
  apply nondegenerate
  intro t
  obtain ⟨v, hv⟩ := onto t
  rw [← show (fun i => dot (A i) v) = t from funext hv, transpose_dot]
  have z : (fun k => dot (fun i => A i k) c) = (fun _ => 0) := funext h
  rw [z, dot_symm, dot_zero]

theorem onto_le (A : Fin r → Fin p → K)
    (onto : ∀ t : Fin r → K, ∃ v : Fin p → K, ∀ i, dot (A i) v = t i) :
    r ≤ p := columns_le_rows _ (onto_independent A onto)

end CapacityRank
#print axioms CapacityRank.columns_le_rows
#print axioms CapacityRank.selected_rows_le
#print axioms CapacityRank.official_bound
#print axioms CapacityRank.onto_le
