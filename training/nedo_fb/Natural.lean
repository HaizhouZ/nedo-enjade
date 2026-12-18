import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

noncomputable section
open scoped BigOperators
namespace FrozenSchur
abbrev V (n : ℕ) := Fin n → ℝ
def dot {n} (x y : V n) : ℝ := ∑ i, x i * y i
variable {n : ℕ} (A : V n →ₗ[ℝ] V n) (b d h s : V n)
def quad : ℝ := dot d (A d) / 2 - dot d b
def residual : V n := A d - b
def naturalSq : ℝ := dot d (A d)

private theorem dot_add_l (x y z : V n) : dot (x+y) z = dot x z + dot y z := by
  simp [dot, add_mul, Finset.sum_add_distrib]
private theorem dot_add_r (x y z : V n) : dot x (y+z) = dot x y + dot x z := by
  simp [dot, mul_add, Finset.sum_add_distrib]
private theorem dot_sub_l (x y z : V n) : dot (x-y) z = dot x z - dot y z := by
  simp [dot, sub_mul, Finset.sum_sub_distrib]
private theorem dot_sub_r (x y z : V n) : dot x (y-z) = dot x y - dot x z := by
  simp [dot, mul_sub, Finset.sum_sub_distrib]
private theorem dot_smul_l (t : ℝ) (x y : V n) : dot (t • x) y = t * dot x y := by
  simp [dot, Finset.mul_sum, mul_assoc]
private theorem dot_smul_r (t : ℝ) (x y : V n) : dot x (t • y) = t * dot x y := by
  simp [dot, Finset.mul_sum, mul_left_comm]

-- s represents the exact solution only in the specification; quad never uses it.
theorem energy_difference (sym : ∀ x y, dot x (A y) = dot y (A x)) (hs : A s = b) :
    quad A b d = (naturalSq A (d-s) - naturalSq A s) / 2 := by
  rw [← hs]
  simp only [quad, naturalSq, map_sub, dot_sub_l, dot_sub_r]
  rw [sym s d]
  ring

theorem natural_nonnegative (pos : ∀ x : V n, x ≠ 0 → 0 < dot x (A x)) :
    0 ≤ naturalSq A d := by
  by_cases hd : d = 0
  · simp [naturalSq, hd, dot]
  · exact le_of_lt (pos d hd)

theorem along (sym : ∀ x y, dot x (A y) = dot y (A x)) (t : ℝ) :
    quad A b (d+t • h) = quad A b d + t * dot h (residual A b d) + t*t*(dot h (A h)/2) := by
  simp only [quad, residual, map_add, map_smul, dot_add_l, dot_add_r, dot_sub_r,
    dot_smul_l, dot_smul_r]
  rw [sym d h]
  ring

theorem gradient (sym : ∀ x y, dot x (A y) = dot y (A x)) :
    HasDerivAt (fun t : ℝ => quad A b (d+t • h)) (dot h (residual A b d)) 0 := by
  simp_rw [along A b d h sym]
  convert (hasDerivAt_const (0:ℝ) (quad A b d)).add
    ((hasDerivAt_id (0:ℝ)).mul_const (dot h (residual A b d))) |>.add
    (((hasDerivAt_id (0:ℝ)).mul (hasDerivAt_id (0:ℝ))).mul_const (dot h (A h)/2)) using 1
  simp

-- The dual squared norm of a covector r is <v, A v>, with A v = r.
-- Positive definiteness makes this independent of the representative.
def HasDualSq (r : V n) (q : ℝ) := ∃ v, A v = r ∧ naturalSq A v = q

theorem dual_unique (pos : ∀ x : V n, x ≠ 0 → 0 < dot x (A x)) {r : V n} {u v : ℝ}
    (hu : HasDualSq A r u) (hv : HasDualSq A r v) : u = v := by
  obtain ⟨x, hx, rfl⟩ := hu
  obtain ⟨y, hy, rfl⟩ := hv
  have he : x = y := by
    by_contra hn
    have hp := pos (x-y) (sub_ne_zero.mpr hn)
    simp [map_sub, hx, hy, dot] at hp
  rw [he]

theorem dual_change (sym : ∀ x y, dot x (A y) = dot y (A x)) (hs : A s = b) :
    ∃ q q₀, HasDualSq A (residual A b d) q ∧ HasDualSq A (residual A b 0) q₀ ∧
      quad A b d = (q-q₀)/2 := by
  refine ⟨naturalSq A (d-s), naturalSq A s, ⟨d-s, ?_, rfl⟩, ⟨-s, ?_, ?_⟩, energy_difference A b d s sym hs⟩
  · simp [residual, hs]
  · simp [residual, hs]
  · simp [naturalSq, dot]
-- Operation order in natural_increment: sum_i d_i * (0.5 (Ad)_i - b_i).
def runtimeValue (v av rhs : V n) : ℝ := ∑ i, v i * ((1/2 : ℝ) * av i - rhs i)
theorem runtime_matches : runtimeValue d (A d) b = quad A b d := by
  simp only [runtimeValue, quad, dot, mul_sub, Finset.sum_sub_distrib]
  congr 1
  conv_rhs => rw [div_eq_inv_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem combined_gradient (sym : ∀ x y, dot x (A y) = dot y (A x))
    (soc : ℝ → ℝ) (dsoc : ℝ) (hsoc : HasDerivAt soc dsoc 0) :
    HasDerivAt (fun t : ℝ => runtimeValue (d+t • h) (A (d+t • h)) b + soc t)
      (dot h (residual A b d) + dsoc) 0 := by
  simp_rw [runtime_matches]
  exact (gradient A b d h sym).add hsoc
end FrozenSchur
