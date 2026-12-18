import GraphBound

/-! Absolute response of the bounded vector head in wide/network.py.

The graph acts on nonnegative squared radii, independently of the raw network
output. No assumption on the raw network, its depth or its weights is needed.
The statement concerns distance from zero in normalized coordinates. -/

open Lean.Grind GraphBound
namespace Amplification

variable {K : Type} [Field K] {n m : Nat}

private theorem sum_zero : sum (fun _ : Fin n => (0 : K)) = 0 := by
  unfold sum
  induction List.finRange n with
  | nil => rfl
  | cons i s ih =>
    change (0 : K) + total s _ = 0
    rw [ih]
    grind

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

private theorem scale_sum (d : K) (f : Fin n → K) :
    sum (fun i => d * f i) = d * sum f := by
  unfold sum
  induction List.finRange n with
  | nil => simp only [total, List.foldr_nil]; grind
  | cons i s ih =>
    change d * f i + total s (fun j => d * f j) = d * (f i + total s f)
    rw [ih]
    grind

private theorem right_scale (f : Fin n → K) (d : K) :
    sum (fun i => f i * d) = sum f * d := by
  have h : (fun i => f i * d) = (fun i => d * f i) := by funext i; grind
  rw [h, scale_sum]
  grind

private theorem exchange (a : Matrix n K) :
    sum (fun i => sum (a i)) = sum (fun j => sum (fun i => a i j)) := by
  have aux (s : List (Fin n)) :
      total s (fun i => sum (a i)) = sum (fun j => total s (fun i => a i j)) := by
    induction s with
    | nil => exact sum_zero.symm
    | cons i s ih =>
      change sum (a i) + total s (fun i => sum (a i)) =
        sum (fun j => a i j + total s (fun i => a i j))
      rw [ih, sum_add]
  exact aux (List.finRange n)

private theorem delta_sum (j : Fin n) :
    sum (fun i => if i = j then (1 : K) else 0) = 1 := by
  have distinct : (List.finRange n).Nodup := by
    apply List.pairwise_iff_getElem.mpr
    intro i k hi hk hlt he
    rw [List.getElem_finRange, List.getElem_finRange] at he
    have : i = k := congrArg Fin.val he
    omega
  have mem : j ∈ List.finRange n := by
    apply List.mem_iff_getElem.mpr
    refine ⟨j.val, by simp, ?_⟩
    rw [List.getElem_finRange]
    rfl
  let δ := fun i => if i = j then (1 : K) else 0
  have aux (s : List (Fin n)) (nd : s.Nodup) :
      total s δ = if j ∈ s then 1 else 0 := by
    induction s with
    | nil => simp [total]
    | cons i s ih =>
      obtain ⟨notin, nd'⟩ := List.nodup_cons.mp nd
      change δ i + total s δ = _
      rw [ih nd']
      by_cases h : i = j
      · subst i
        simp [δ, notin]
        grind
      · simp [δ, h, Ne.symm h]
        grind
  exact (aux _ distinct).trans (if_pos mem)

-- The (clipped) identity column at an isolated node keeps its full radius.
def column (P : Matrix n K) (j : Fin n) := sum (fun i => P i j)

def W [DecidableEq K] (P : Matrix n K) (i j : Fin n) : K :=
  if column P j = 0 then (if i = j then 1 else 0) else P i j / column P j

theorem columns_one [DecidableEq K] (P : Matrix n K) (j : Fin n) :
    column (W P) j = 1 := by
  unfold column
  by_cases zero : column P j = 0
  · simp only [W, if_pos zero]
    exact delta_sum j
  · simp only [W, if_neg zero, Field.div_eq_mul_inv]
    rw [right_scale]
    exact Field.mul_inv_cancel zero

theorem transport_mass (T : Matrix n K) (mass : ∀ j, column T j = 1)
    (u : Fin n → K) : sum (mul T u) = sum u := by
  have e := exchange (fun i j => T i j * u j)
  change sum (mul T u) = sum (fun j => sum (fun i => T i j * u j)) at e
  rw [e]
  apply congrArg sum
  funext j
  rw [right_scale]
  change column T j * u j = u j
  rw [mass, Semiring.one_mul]

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

private theorem sum_mono {f g : Fin n → K} (h : ∀ i, f i ≤ g i) :
    sum f ≤ sum g := by
  unfold sum
  induction List.finRange n with
  | nil => exact Std.le_refl _
  | cons i s ih =>
    change f i + total s f ≤ g i + total s g
    have := h i
    grind

private theorem sum_pos {f : Fin n → K} (h : ∀ i, 0 ≤ f i) : 0 ≤ sum f := by
  have h' := sum_mono (f := fun _ => 0) h
  rwa [sum_zero] at h'

private theorem inv_pos (a : K) (h : 0 ≤ a) : 0 ≤ a⁻¹ := by
  by_cases zero : a = 0
  · rw [zero, Field.inv_zero]
    exact Std.le_refl _
  have hc := Field.mul_inv_cancel zero
  have eq : a * (a⁻¹)^2 = a⁻¹ := by grind
  have b := OrderedRing.mul_nonneg h (show 0 ≤ (a⁻¹)^2 from OrderedRing.sq_nonneg)
  rwa [eq] at b

theorem columns_nonnegative [DecidableEq K] (P : Matrix n K)
    (pos : ∀ i j, 0 ≤ P i j) (i j : Fin n) : 0 ≤ W P i j := by
  unfold W
  split
  · split <;> grind
  · rw [Field.div_eq_mul_inv]
    exact OrderedRing.mul_nonneg (pos i j) (inv_pos _ (sum_pos (fun k => pos k j)))

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem row_is_column (P : Matrix n K) (sym : ∀ i j, P i j = P j i) (j : Fin n) :
    degree P j = column P j := by
  exact congrArg sum (funext (fun i => sym j i))

-- L repetitions of (I + T)/2, with the same matrix T at each step.
def step (T : Matrix n K) (u : Fin n → K) (i : Fin n) :=
  (u i + mul T u i) / 2

def spread (T : Matrix n K) (u : Fin n → K) : Nat → Fin n → K
  | 0 => u
  | l+1 => step T (spread T u l)

theorem spread_mass (T : Matrix n K) (mass : ∀ j, column T j = 1)
    (u : Fin n → K) (L : Nat) : sum (spread T u L) = sum u := by
  induction L with
  | zero => rfl
  | succ l ih =>
    rw [spread]
    unfold step
    simp only [Field.div_eq_mul_inv]
    rw [right_scale, sum_add, transport_mass T mass, ih]
    have := Field.mul_inv_cancel (show (2 : K) ≠ 0 by grind)
    grind

theorem spread_nonnegative (T : Matrix n K) (ht : ∀ i j, 0 ≤ T i j)
    (u : Fin n → K) (hu : ∀ i, 0 ≤ u i) (L : Nat) :
    ∀ i, 0 ≤ spread T u L i := by
  induction L with
  | zero => exact hu
  | succ l ih =>
    intro i
    have incoming : 0 ≤ mul T (spread T u l) i :=
      sum_pos (fun j => OrderedRing.mul_nonneg (ht i j) (ih j))
    rw [spread, step, Field.div_eq_mul_inv]
    exact OrderedRing.mul_nonneg (by have := ih i; grind) (inv_pos _ (by grind))

abbrev Signal (n m : Nat) (K : Type) := Fin n → Fin m → K

def energy (x : Signal n m K) := sum (fun i => normSq (x i))

theorem norm_nonnegative (z : Fin m → K) : 0 ≤ normSq z :=
  sum_pos (fun _ => OrderedRing.sq_nonneg)

theorem energy_nonnegative (x : Signal n m K) : 0 ≤ energy x :=
  sum_pos (fun i => norm_nonnegative (x i))

def radiusSq [DecidableEq K] (P : Matrix n K) (x : Signal n m K) (L : Nat) :=
  spread (W P) (fun i => normSq (x i)) L

theorem radius_mass [DecidableEq K] (P : Matrix n K) (x : Signal n m K) (L : Nat) :
    sum (radiusSq P x L) = energy x :=
  spread_mass (W P) (columns_one P) _ L

theorem radius_nonnegative [DecidableEq K] (P : Matrix n K) (pos : ∀ i j, 0 ≤ P i j)
    (x : Signal n m K) (L : Nat) : ∀ i, 0 ≤ radiusSq P x L i :=
  spread_nonnegative (W P) (columns_nonnegative P pos)
    _ (fun i => norm_nonnegative (x i)) L

structure Sqrt (K : Type) [Field K] [LE K] where
  root : K → K
  law : ∀ a, 0 ≤ a → (root a)^2 = a
  nonneg : ∀ a, 0 ≤ a → 0 ≤ root a

-- If the radius vanishes the network explicitly returns the zero vector.
def cap [DecidableEq K] (s : Sqrt K) (r : K) (z : Fin m → K) (k : Fin m) :=
  if r = 0 then 0 else (s.root r / s.root (r + normSq z)) * z k

private theorem coefficient (s : Sqrt K) (r u : K) (hr : 0 < r) (hu : 0 ≤ u) :
    (s.root r / s.root (r+u))^2 * u ≤ r := by
  let t := s.root (r+u)
  have ht : t^2 = r+u := s.law _ (by grind)
  have ne : t ≠ 0 := by grind
  have inv := Field.mul_inv_cancel ne
  have hr' : (s.root r)^2 = r := s.law _ (by grind)
  have eq : (s.root r / t)^2 * (r+u) = r := by
    rw [Field.div_eq_mul_inv]
    calc
      _ = (s.root r)^2 * (t * t⁻¹)^2 := by rw [← ht]; grind
      _ = r := by rw [inv, hr']; grind
  have h := OrderedRing.mul_le_mul_of_nonneg_left (show u ≤ r+u by grind)
    (show 0 ≤ (s.root r / t)^2 from OrderedRing.sq_nonneg)
  rw [eq] at h
  exact h

theorem cap_bound [DecidableEq K] (s : Sqrt K) (r : K) (hr : 0 ≤ r)
    (z : Fin m → K) : normSq (cap s r z) ≤ r := by
  by_cases hz : r = 0
  · simp only [normSq, cap, if_pos hz, Semiring.pow_two, Semiring.zero_mul, sum_zero]
    exact hr
  let a := s.root r / s.root (r + normSq z)
  have pt (k : Fin m) : (cap s r z k)^2 = a^2 * (z k)^2 := by
    unfold cap
    rw [if_neg hz]
    change (a * z k)^2 = _
    grind
  unfold normSq
  simp only [pt]
  rw [scale_sum]
  exact coefficient s r (normSq z) (by grind) (norm_nonnegative z)

variable [DecidableEq K]

def bounded (s : Sqrt K) (P : Matrix n K) (L : Nat) (x z : Signal n m K) :=
  fun i => cap s (radiusSq P x L i) (z i)

theorem bounded_energy (s : Sqrt K) (P : Matrix n K) (pos : ∀ i j, 0 ≤ P i j)
    (L : Nat) (x z : Signal n m K) : energy (bounded s P L x z) ≤ energy x := by
  have le := sum_mono (fun i => cap_bound s _ (radius_nonnegative P pos x L i) (z i))
  rw [radius_mass] at le
  exact le

def residual (x b : Signal n m K) := fun i k => x i k + (19/20 : K) * b i k

omit [DecidableEq K] in
private theorem coordinate (x b : K) :
    20*x^2 + (-19)*b^2 ≤ 400*(x+(19/20)*b)^2 ∧
      400*(x+(19/20)*b)^2 ≤ 780*x^2 + 741*b^2 := by
  have scale : 20*(x+(19/20)*b) = 20*x + 19*b := by
    have := Field.mul_inv_cancel (show (20 : K) ≠ 0 by grind)
    rw [Field.div_eq_mul_inv]
    grind
  have identity (t : K) : 400*t^2 = (20*t)^2 := by grind
  rw [identity, scale]
  have add : 0 ≤ (x+b)^2 := OrderedRing.sq_nonneg
  have sub : 0 ≤ (x-b)^2 := OrderedRing.sq_nonneg
  grind

omit [DecidableEq K] in
private theorem component_sum (x b : Fin m → K) :
    20*normSq x + (-19)*normSq b ≤ 400*normSq (fun k => x k+(19/20)*b k) ∧
    400*normSq (fun k => x k+(19/20)*b k) ≤ 780*normSq x + 741*normSq b := by
  have lo := sum_mono (fun k => (coordinate (x k) (b k)).1)
  have hi := sum_mono (fun k => (coordinate (x k) (b k)).2)
  rw [sum_add, scale_sum, scale_sum, scale_sum] at lo hi
  exact ⟨lo, hi⟩

-- This uses only the global residual energy bound. The residual at one
-- vertex may be larger than the local input if its neighbors are active.
omit [DecidableEq K] in
theorem residual_energy (x b : Signal n m K) (h : energy b ≤ energy x) :
    energy x ≤ 400 * energy (residual x b) ∧
      400 * energy (residual x b) ≤ 1521 * energy x := by
  have lo := sum_mono (fun i => (component_sum (x i) (b i)).1)
  have hi := sum_mono (fun i => (component_sum (x i) (b i)).2)
  rw [sum_add, scale_sum, scale_sum, scale_sum] at lo hi
  change 20*energy x + (-19)*energy b ≤ 400*energy (residual x b) at lo
  change 400*energy (residual x b) ≤ 780*energy x + 741*energy b at hi
  grind

def output (s : Sqrt K) (P : Matrix n K) (L : Nat) (x z : Signal n m K) :=
  residual x (bounded s P L x z)

def amplitude (s : Sqrt K) (x : Signal n m K) := s.root (energy x)

omit [DecidableEq K] in
private theorem square_order (a b : K) (hb : 0 ≤ b) (h : a^2 ≤ b^2) : a ≤ b := by
  by_cases ha : a ≤ b
  · exact ha
  have := OrderedRing.mul_pos (show 0 < a-b by grind) (show 0 < a+b by grind)
  grind

omit [DecidableEq K] in
theorem amplitude_of_energy (s : Sqrt K) (x y : Signal n m K)
    (lo : energy x ≤ 400 * energy y) (hi : 400 * energy y ≤ 1521 * energy x) :
    (1/20 : K) * amplitude s x ≤ amplitude s y ∧
      amplitude s y ≤ (39/20 : K) * amplitude s x := by
  let a := amplitude s x
  let b := amplitude s y
  have na : 0 ≤ a := s.nonneg _ (energy_nonnegative x)
  have nb : 0 ≤ b := s.nonneg _ (energy_nonnegative y)
  have ax : a^2 = energy x := s.law _ (energy_nonnegative x)
  have by' : b^2 = energy y := s.law _ (energy_nonnegative y)
  rw [← ax, ← by'] at lo hi
  have l := square_order a (20*b) (by grind) (by grind)
  have u := square_order (20*b) (39*a) (by grind) (by grind)
  have half := inv_pos (20 : K) (by grind)
  have le := OrderedRing.mul_le_mul_of_nonneg_left l half
  have ge := OrderedRing.mul_le_mul_of_nonneg_left u half
  have eq : (20:K)⁻¹ * (20*b) = b := by
    have := Field.mul_inv_cancel (show (20:K) ≠ 0 by grind)
    grind
  rw [eq] at le ge
  have e1 : (1/20 : K)*a = (20:K)⁻¹ * a := by rw [Field.div_eq_mul_inv]; grind
  have e2 : (39/20 : K)*a = (20:K)⁻¹ * (39*a) := by rw [Field.div_eq_mul_inv]; grind
  change (1/20)*a ≤ b ∧ b ≤ (39/20)*a
  rw [e1, e2]
  exact ⟨le,ge⟩

-- Norm bounds 0.05 and 1.95 hold simultaneously for every z and L.
theorem amplification (s : Sqrt K) (P : Matrix n K) (pos : ∀ i j, 0 ≤ P i j)
    (L : Nat) (x z : Signal n m K) :
    (1/20 : K) * amplitude s x ≤ amplitude s (output s P L x z) ∧
      amplitude s (output s P L x z) ≤ (39/20 : K) * amplitude s x := by
  have bounds := residual_energy x _ (bounded_energy s P pos L x z)
  exact amplitude_of_energy s x (output s P L x z) bounds.1 bounds.2

-- The slow variant divides the entire output by four.
def slow (s : Sqrt K) (P : Matrix n K) (L : Nat) (x z : Signal n m K) :=
  fun i k => output s P L x z i k / 4

omit [DecidableEq K] in
private theorem fourth_energy (x : Signal n m K) :
    16 * energy (fun i k => x i k / 4) = energy x := by
  have eq (t : K) : 16 * (t/4)^2 = t^2 := by
    have h : 4 * (t/4) = t := by
      have := Field.mul_inv_cancel (show (4:K) ≠ 0 by grind)
      rw [Field.div_eq_mul_inv]
      grind
    have a (v : K) : 16*v^2 = (4*v)^2 := by grind
    rw [a, h]
  unfold energy
  rw [← scale_sum]
  apply congrArg sum
  funext i
  unfold normSq
  rw [← scale_sum]
  simp only [eq]

theorem slow_amplification (s : Sqrt K) (P : Matrix n K) (pos : ∀ i j, 0 ≤ P i j)
    (L : Nat) (x z : Signal n m K) :
    (1/80 : K) * amplitude s x ≤ amplitude s (slow s P L x z) ∧
      amplitude s (slow s P L x z) ≤ (39/80 : K) * amplitude s x := by
  let y := output s P L x z
  let v := slow s P L x z
  have e : 16 * energy v = energy y := fourth_energy y
  have hy : 0 ≤ amplitude s y := s.nonneg _ (energy_nonnegative y)
  have hv : 0 ≤ amplitude s v := s.nonneg _ (energy_nonnegative v)
  have sy : (amplitude s y)^2 = energy y := s.law _ (energy_nonnegative y)
  have sv : (amplitude s v)^2 = energy v := s.law _ (energy_nonnegative v)
  have equal : amplitude s y = 4*amplitude s v := by
    rw [← sv, ← sy] at e
    have := square_order (amplitude s y) (4*amplitude s v) (by grind) (by grind)
    have := square_order (4*amplitude s v) (amplitude s y) hy (by grind)
    grind
  have h := amplification s P pos L x z
  rw [equal] at h
  have q (t : K) : (t/20) * amplitude s x = 4*((t/80)*amplitude s x) := by
    have := Field.mul_inv_cancel (show (20:K) ≠ 0 by grind)
    have := Field.mul_inv_cancel (show (80:K) ≠ 0 by grind)
    simp only [Field.div_eq_mul_inv]
    grind
  rw [q, q] at h
  grind

-- Vanishing output is equivalent to a vanishing input, even when the
-- network producing z depends on x and on an arbitrary history.
omit [DecidableEq K] in
private theorem entry_le {f : Fin n → K} (pos : ∀ j, 0 ≤ f j) (i : Fin n) :
    f i ≤ sum f := by
  let e := fun j => if j = i then (1 : K) else 0
  have h (j : Fin n) : e j * f i ≤ f j := by
    unfold e
    split
    · rename_i eq
      rw [eq, Semiring.one_mul]
      exact Std.le_refl _
    · rw [Semiring.zero_mul]
      exact pos j
  have le := sum_mono h
  rw [right_scale, show sum e = 1 from delta_sum i, Semiring.one_mul] at le
  exact le

omit [DecidableEq K] in
theorem energy_zero (x : Signal n m K) : energy x = 0 ↔ x = fun _ _ => 0 := by
  constructor
  · intro hz
    funext i k
    have hi : normSq (x i) ≤ energy x := entry_le (fun j => norm_nonnegative (x j)) i
    have hk : (x i k)^2 ≤ normSq (x i) :=
      entry_le (f := fun k => (x i k)^2) (fun _ => OrderedRing.sq_nonneg) k
    have hsq : 0 ≤ (x i k)^2 := OrderedRing.sq_nonneg
    have z : (x i k)^2 = 0 := by grind
    grind
  · rintro rfl
    simp only [energy, normSq, Semiring.pow_two, Semiring.zero_mul, sum_zero]

theorem output_zero_iff (s : Sqrt K) (P : Matrix n K) (pos : ∀ i j, 0 ≤ P i j)
    (L : Nat) (x z : Signal n m K) :
    output s P L x z = (fun _ _ => 0) ↔ x = fun _ _ => 0 := by
  rw [← energy_zero, ← energy_zero]
  have lo := energy_nonnegative x
  have hi := energy_nonnegative (output s P L x z)
  have bound : energy x ≤ 400 * energy (output s P L x z) ∧
      400 * energy (output s P L x z) ≤ 1521 * energy x :=
    residual_energy x _ (bounded_energy s P pos L x z)
  grind

-- Match the implementation: for symmetric P, P applied to ones gives the
-- column masses. A zero-mass vertex copies its radius without averaging.
def codeStep (P : Matrix n K) (u : Fin n → K) (i : Fin n) :=
  if degree P i = 0 then u i
  else (u i + mul P (fun j => u j / (if degree P j = 0 then 1 else degree P j)) i) / 2

theorem step_matches_code (P : Matrix n K) (pos : ∀ i j, 0 ≤ P i j)
    (sym : ∀ i j, P i j = P j i) (u : Fin n → K) :
    step (W P) u = codeStep P u := by
  have clear (i j : Fin n) (hi : degree P i = 0) : P i j = 0 := by
    have h : P i j ≤ degree P i := entry_le (pos i) j
    have := pos i j
    grind
  funext i
  unfold step codeStep
  by_cases hi : degree P i = 0
  · rw [if_pos hi]
    have col_i : column P i = 0 := (row_is_column P sym i).symm.trans hi
    have row (j : Fin n) : W P i j = (if j = i then 1 else 0) := by
      by_cases eq : j = i
      · subst j
        simp only [W, if_pos col_i]
      · unfold W
        rw [if_neg eq]
        split
        · rw [if_neg (Ne.symm eq)]
        · rw [clear i j hi, Field.div_eq_mul_inv, Semiring.zero_mul]
    have e : mul (W P) u i = u i := by
      have term (j : Fin n) :
          W P i j * u j = (if j = i then (1:K) else 0) * u i := by
        rw [row j]
        split <;> grind
      simp only [mul, term]
      rw [right_scale, delta_sum, Semiring.one_mul]
    rw [e, Field.div_eq_mul_inv]
    have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
    grind
  · rw [if_neg hi]
    suffices h : mul (W P) u i =
        mul P (fun j => u j / (if degree P j = 0 then 1 else degree P j)) i by rw [h]
    unfold mul
    apply congrArg sum
    funext j
    unfold W
    rw [← row_is_column P sym j]
    by_cases hj : degree P j = 0
    · have ne : i ≠ j := by intro h; exact hi (h.symm ▸ hj)
      rw [if_pos hj, if_neg ne, Semiring.zero_mul, sym i j, clear j i hj, Semiring.zero_mul]
    · simp only [if_neg hj, Field.div_eq_mul_inv]
      grind

end Amplification

#print axioms Amplification.step_matches_code
#print axioms Amplification.radius_mass
#print axioms Amplification.bounded_energy
#print axioms Amplification.amplification
#print axioms Amplification.slow_amplification
#print axioms Amplification.output_zero_iff
