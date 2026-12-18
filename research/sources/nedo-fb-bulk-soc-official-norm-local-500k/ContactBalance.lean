import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

noncomputable section
namespace ContactBalance

-- Along a displacement direction, the derivative of each squared, zero
-- residual vanishes even if its derivative includes multiplier recovery.
theorem half_square_at_root {F : ℝ → ℝ} {p v : ℝ}
    (h : HasDerivAt F v p) (hz : F p = 0) :
    HasDerivAt (fun t => F t * F t / 2) 0 p := by
  simpa [hz] using (h.mul h).div_const 2

-- A single frictionless normal contact in scaled coordinates. J = 1,
-- c = q = incoming load = 1, width = 1/2. t is a trial displacement.
def gap (t : ℝ) := t - 1/2
def load (t : ℝ) :=
  let y := 1 - gap t
  if y < 1 then max 0 (y / 2) else max 0 (y - 1/2)
def phi (t : ℝ) :=
  let a := load t
  let b := gap t + min (1/2) a
  Real.sqrt (a*a + b*b) - a - b

theorem hard_branch {t : ℝ} (ht : t < 1/2) :
    load t = 1-t ∧ gap t + min (1/2) (load t) = t := by
  have hy : ¬ (1 - gap t < 1) := by unfold gap; linarith
  have hp : 0 ≤ 1 - gap t - 1/2 := by unfold gap; linarith
  have hl : load t = 1-t := by
    unfold load
    rw [if_neg hy, max_eq_right hp]
    unfold gap
    ring
  refine ⟨hl, ?_⟩
  rw [hl, min_eq_left (by linarith)]
  unfold gap
  ring

private def f (t : ℝ) := Real.sqrt ((1-t)*(1-t)+t*t) - 1

theorem contact_at_zero : phi 0 = 0 ∧ DifferentiableAt ℝ phi 0 := by
  have eqn : phi =ᶠ[nhds (0:ℝ)] f := by
    filter_upwards [gt_mem_nhds (show (0:ℝ) < 1/2 by norm_num)] with t h
    obtain ⟨hl,hb⟩ := hard_branch h
    change Real.sqrt (_ * _ + _ * _) - load t - _ = _
    rw [hb, hl]
    unfold f
    ring
  have p : DifferentiableAt ℝ (fun t : ℝ => (1-t)*(1-t)+t*t) 0 :=
    ((differentiableAt_const _).sub differentiableAt_id).mul
      ((differentiableAt_const _).sub differentiableAt_id) |>.add
        (differentiableAt_id.mul differentiableAt_id)
  have hf : DifferentiableAt ℝ f 0 :=
    (p.sqrt (by norm_num)).sub (differentiableAt_const _)
  exact ⟨by rw [eqn.eq_of_nhds]; norm_num [f], hf.congr_of_eventuallyEq eqn⟩

-- Quadratic inertial bulk energy; k sets the imposed bulk load at t = 0.
def bulk (k t : ℝ) := (t+k)*(t+k)/2
def score (k t : ℝ) := bulk k t + phi t * phi t / 2
def balance (k t : ℝ) := (t+k) - load t

theorem computed_score_derivative (k : ℝ) : deriv (score k) 0 = k := by
  obtain ⟨hz,hd⟩ := contact_at_zero
  have h : HasDerivAt (fun t : ℝ => t+k) 1 0 := (hasDerivAt_id 0).add_const k
  have he : HasDerivAt (bulk k) k 0 := by
    convert (h.mul h).div_const 2 using 1
    simp [bulk]
  have hs : HasDerivAt (score k) (k + 0) 0 :=
    HasDerivAt.add he (half_square_at_root hd.hasDerivAt hz)
  simpa using hs.deriv

-- Both failures, at a smooth loaded contact, with full recovery differentiated.
theorem equilibrium_but_not_stationary : balance 1 0 = 0 ∧ deriv (score 1) 0 = 1 := by
  rw [computed_score_derivative]
  norm_num [balance, load, gap]

theorem stationary_but_not_equilibrium : deriv (score 0) 0 = 0 ∧ balance 0 0 = -1 := by
  rw [computed_score_derivative]
  norm_num [balance, load, gap]

end ContactBalance
