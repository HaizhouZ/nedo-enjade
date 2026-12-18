import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

noncomputable section
open scoped BigOperators
namespace NeDOMerit

-- verify_merit.py extracts these scalar operations from Operator.score and merit.
-- Axis reduction is over the free vertex and Cartesian indices of ONE sample.
-- BEGIN EXTRACTED
def eqPart {n : ℕ} (r : Fin n → ℝ) : ℝ := (0.5 * (∑ i, r i ^ 2))
def normalPart (f : ℝ) : ℝ := ((0.5 * f) * f)
def tangentPart (friction : Bool) (fx fy c u v : ℝ) : ℝ := (0.5 * (((fx * fx) + (fy * fy)) + (if friction then 0.0 else (c * ((u * u) + (v * v))))))
def dualSeed (socDual stencilSeed : ℝ) : ℝ := (socDual + (stencilSeed * (-1.0)))
def total (equilibrium a b : ℝ) : ℝ := ((equilibrium + a) + b)
-- END EXTRACTED

theorem eq_nonneg {n} (r : Fin n → ℝ) : 0 ≤ eqPart r := by
  unfold eqPart
  positivity

theorem eq_zero {n} (r : Fin n → ℝ) : eqPart r = 0 ↔ ∀ i, r i = 0 := by
  unfold eqPart
  simp only [mul_eq_zero, show (0.5 : ℝ) ≠ 0 by norm_num, false_or]
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (r i))]
  simp

theorem normal_zero (f : ℝ) : normalPart f = 0 ↔ f = 0 := by
  simp [normalPart, show (0.5 : ℝ) ≠ 0 by norm_num]

theorem normal_nonneg (f : ℝ) : 0 ≤ normalPart f := by
  unfold normalPart
  nlinarith [sq_nonneg f]

theorem tangent_nonneg (s : Bool) (x y c u v : ℝ) (hc : 0 < c) :
    0 ≤ tangentPart s x y c u v := by
  cases s <;> simp [tangentPart] <;> nlinarith [sq_nonneg x, sq_nonneg y,
    mul_nonneg hc.le (add_nonneg (sq_nonneg u) (sq_nonneg v))]

theorem tangent_zero (s : Bool) (x y c u v : ℝ) (hc : 0 < c) :
    tangentPart s x y c u v = 0 ↔ x = 0 ∧ y = 0 ∧ (s = false → u = 0 ∧ v = 0) := by
  have two (a b : ℝ) : a*a + b*b = 0 ↔ a=0 ∧ b=0 := by
    rw [add_eq_zero_iff_of_nonneg (mul_self_nonneg a) (mul_self_nonneg b)]
    simp
  cases s
  · simp only [tangentPart, Bool.false_eq_true, if_false, mul_eq_zero,
      show (0.5 : ℝ) ≠ 0 by norm_num, false_or, imp_self, true_implies]
    rw [add_eq_zero_iff_of_nonneg (add_nonneg (mul_self_nonneg x) (mul_self_nonneg y))
      (mul_nonneg hc.le (add_nonneg (mul_self_nonneg u) (mul_self_nonneg v))), mul_eq_zero,
      two, two]
    simp [hc.ne', and_assoc]
  · norm_num [tangentPart, two]

-- Each contact term is a square, including the frictionless tangent force
-- penalty. The following theorem applies to any number of active contacts.
theorem complete_zero {n m : ℕ} (r : Fin n → ℝ) (a b : Fin m → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i) :
    total (eqPart r) (∑ i, a i) (∑ i, b i) = 0 ↔
      (∀ i, r i = 0) ∧ (∀ i, a i = 0) ∧ (∀ i, b i = 0) := by
  unfold total
  rw [add_eq_zero_iff_of_nonneg (add_nonneg (eq_nonneg r) (Finset.sum_nonneg (fun i _ => ha i)))
      (Finset.sum_nonneg (fun i _ => hb i)),
      add_eq_zero_iff_of_nonneg (eq_nonneg r) (Finset.sum_nonneg (fun i _ => ha i)), eq_zero,
      Finset.sum_eq_zero_iff_of_nonneg (fun i _ => ha i),
      Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hb i)]
  simp [and_assoc]

-- Express precisely the three production partial sums as sums of squares
-- so the zero and derivative lemmas apply to the actual extracted scalar.
theorem compiled_norm {n m : ℕ} (r : Fin n → ℝ) (fr : Fin m → Bool)
    (f x y c u v : Fin m → ℝ) (hc : ∀ i, 0 ≤ c i) :
    total (eqPart r) (∑ i, normalPart (f i))
      (∑ i, tangentPart (fr i) (x i) (y i) (c i) (u i) (v i)) =
    eqPart r + eqPart f + eqPart x + eqPart y +
      eqPart (fun i => if fr i then 0 else Real.sqrt (c i) * u i) +
      eqPart (fun i => if fr i then 0 else Real.sqrt (c i) * v i) := by
  unfold total eqPart normalPart tangentPart
  simp only [Finset.mul_sum, add_assoc]
  apply congrArg (_ + ·)
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib,
      ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  cases h : fr i <;> simp [h, mul_pow, Real.sq_sqrt (hc i)] <;> ring

-- Arbitrary displacement direction t, with fixed incoming dual. r and phi are
-- composed with the branch's recovery, not functions of an independent dual.
theorem eq_derivative {n} (r : Fin n → ℝ → ℝ) (dr : Fin n → ℝ) (t : ℝ)
    (hr : ∀ i, HasDerivAt (r i) (dr i) t) :
    HasDerivAt (fun z => eqPart (fun i => r i z)) (∑ i, r i t * dr i) t := by
  have h := HasDerivAt.sum (u := Finset.univ) (fun i _ => (hr i).pow 2)
  convert (h.const_mul (0.5 : ℝ)) using 1
  simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem merit_derivative {n m} (r : Fin n → ℝ → ℝ) (phi : Fin m → ℝ → ℝ)
    (dr : Fin n → ℝ) (dp : Fin m → ℝ) (t : ℝ)
    (hr : ∀ i, HasDerivAt (r i) (dr i) t) (hp : ∀ i, HasDerivAt (phi i) (dp i) t) :
    HasDerivAt (fun z => eqPart (fun i => r i z) + eqPart (fun i => phi i z))
      ((∑ i, r i t * dr i) + ∑ i, phi i t * dp i) t :=
  (eq_derivative r dr t hr).add (eq_derivative phi dp t hp)

-- One component's contribution to the recovery adjoint (post witness fixed).
-- j is the post contact stencil. l is the actual derivative of the recovered
-- multiplier along the direction. Gathering/scattering sums this identity.
theorem recovery_pullback (r bulkSlope j l socDualSeed socDirect : ℝ) :
    r * (bulkSlope - j*l) + (socDirect + socDualSeed*l) =
      r*bulkSlope + socDirect + dualSeed socDualSeed (j*r)*l := by
  unfold dualSeed
  ring

-- The displacement derivative uses the multiplier recovered AT THE TRIAL.
-- The frozen spatial Jacobian j includes a sign and a barycentric weight.
theorem balance_chain (bulk load : ℝ → ℝ) (j t db dl : ℝ)
    (hb : HasDerivAt bulk db t) (hl : HasDerivAt load dl t) :
    HasDerivAt (fun z => bulk z - j * load z) (db - j*dl) t :=
  hb.sub (hl.const_mul j)

theorem stationary_at_solution {n m} (r : Fin n → ℝ → ℝ) (phi : Fin m → ℝ → ℝ)
    (dr : Fin n → ℝ) (dp : Fin m → ℝ) (t : ℝ)
    (hr : ∀ i, HasDerivAt (r i) (dr i) t) (hp : ∀ i, HasDerivAt (phi i) (dp i) t)
    (hz : ∀ i, r i t = 0) (hpz : ∀ i, phi i t = 0) :
    HasDerivAt (fun z => eqPart (fun i => r i z) + eqPart (fun i => phi i z)) 0 t := by
  simpa [hz,hpz] using merit_derivative r phi dr dp t hr hp

-- The CUDA loaded-plane and loaded-mesh checks: hard width 1/32, rho=1/4,
-- incoming normal load 1. Locally recovery returns 1-4*t and bulk slope is 1.
-- The SOC residual vanishes at the origin, independently of its tangent dp.
theorem loaded_fixture (k : ℝ) (phi : ℝ → ℝ) (dp : ℝ)
    (hp : HasDerivAt phi dp 0) (hz : phi 0 = 0) :
    HasDerivAt (fun t => eqPart (fun _ : Fin 1 => (t+k) - (1-4*t)) +
                           eqPart (fun _ : Fin 1 => phi t)) (5*(k-1)) 0 := by
  have hload : HasDerivAt (fun t : ℝ => 1-4*t) (-4) 0 := by
    convert (hasDerivAt_const 0 (1:ℝ)).sub ((hasDerivAt_id (0:ℝ)).const_mul 4) using 1
    norm_num
  have hbulk := (hasDerivAt_id (0:ℝ)).add_const k
  have h := merit_derivative (fun _ : Fin 1 => fun t => (t+k)-(1-4*t))
    (fun _ : Fin 1 => phi) (fun _ => 1-(-4)) (fun _ => dp) 0
    (fun _ => hbulk.sub hload) (fun _ => hp)
  convert h using 1
  simp [hz]
  ring

end NeDOMerit
