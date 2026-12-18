import Neural
open Lean.Grind
namespace Identifiability
variable {K : Type} [Field K]
set_option maxHeartbeats 1200000

-- The real analytic argument (see REVIEW.md) isolates the slowest
-- exponential in the negative tail. These are the polynomial coefficients
-- after division by exp(intercept). The direction may change all parameters.
theorem polynomial (x a b c da db dc : K) :
    (a*x+b)*dc+c*(1+a*x+b)*(da*x+db) =
    (c*a*da)*x^2 + (a*dc+c*((1+b)*da+a*db))*x + (b*dc+c*(1+b)*db) := by grind

theorem differential (a b c da db dc : K) (ha : a≠0) (hc : c≠0)
    (quadratic : c*a*da=0)
    (linear : a*dc+c*((1+b)*da+a*db)=0)
    (constant : b*dc+c*(1+b)*db=0) :
    da=0 ∧ db=0 ∧ dc=0 := by
  have va := Field.mul_inv_cancel ha
  have vc := Field.mul_inv_cancel hc
  have hda : da=0 := by grind
  have h : dc+c*db=0 := by grind
  grind

-- Equal leading vector-polynomials recover bias b and coefficient c.
-- E represents the positive exponential, not an uninterpreted optimizer.
theorem recover (E : K → K) (nonzero : ∀ x, E x≠0)
    (a b c b' c' : K) (ha : a≠0) (hc : c≠0)
    (slope : a*c*E b=a*c'*E b')
    (intercept : b*c*E b=b'*c'*E b') : b=b' ∧ c=c' := by
  have va := Field.mul_inv_cancel ha
  have vc := Field.mul_inv_cancel hc
  have ve := Field.mul_inv_cancel (nonzero b)
  have t : c*E b=c'*E b' := by grind
  have e : b=b' := by grind
  rw [←e] at t
  grind

-- On a normalized triangle whose two senders are identical, t is the
-- squared length of the receiver and z the angle-dependent cross entry.
-- The frozen-material cross-weight derivative is G_t (dD H(t)).
-- Linear independence of the two function families implies a trivial
-- kernel in all m*n cross-weight coordinates, without any sampled SVD.
open CapacityRank
variable {m n : Nat} {T Z : Type}
def separates {I : Type} (F : I → Fin m → K) :=
  ∀ u : Fin m → K, (∀ i, dot u (F i)=0) → ∀ k, u k=0

theorem cross_weight (H : T → Fin m → K) (G : T → Z → Fin n → K)
    (indH : separates H) (indG : ∀ t, separates (G t))
    (dD : Fin n → Fin m → K)
    (vanish : ∀ t z, dot (fun r => dot (dD r) (H t)) (G t z)=0) :
    ∀ r j, dD r j=0 := by
  intro r j
  apply indH (dD r) _ j
  intro t
  exact indG t _ (vanish t) r

-- Each finite collection of t,z samples having these two right inverses
-- can vary every output entry independently using one shared dD.
theorem onto_grid (H : Fin m → Fin m → K) (G : Fin m → Fin n → Fin n → K)
    (invH : ∀ a : Fin m → K, ∃ v, ∀ i, dot v (H i)=a i)
    (invG : ∀ i, ∀ b : Fin n → K, ∃ v, ∀ j, dot v (G i j)=b j)
    (target : Fin m → Fin n → K) :
    ∃ dD : Fin n → Fin m → K, ∀ i j,
      dot (fun r => dot (dD r) (H i)) (G i j) = target i j := by
  let u := fun i => Classical.choose (invG i (target i))
  let solve := fun r => invH (fun i => u i r)
  let D := fun r => Classical.choose (solve r)
  refine ⟨D,?_⟩
  intro i j
  have e : (fun r => dot (D r) (H i)) = u i := by
    funext r; exact Classical.choose_spec (solve r) i
  rw [e]
  exact Classical.choose_spec (invG i (target i)) j

theorem official_ceiling (J : Fin (384*296) → Fin 113574 → K) :
    ¬ (∀ t : Fin (384*296) → K, ∃ v : Fin 113574 → K, ∀ i, dot (J i) v=t i) := by
  intro h
  have lim := CapacityRank.onto_le J h
  exact (by decide : ¬ 384*296 ≤ (113574:Nat)) lim

-- How the two max-normalized slices remove the ambiguity between a
-- constant offset and the coefficient of a slot held at one.
theorem overlap (p q bias : K)
    (first : p=0 ∧ q+bias=0) (second : q=0 ∧ p+bias=0) :
    p=0 ∧ q=0 ∧ bias=0 := by grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
-- A local lower bound on a finite stacked action map requires a
-- singular-value bound and a controlled Taylor remainder.
theorem local_growth (d s linear change err : K)
    (lb : s*d ≤ linear) (remainder : 2*err ≤ s*d)
    (tri : linear ≤ change+err) : s*d ≤ 2*change := by grind

-- A nonlinear policy contributes its own second-order term to the
-- fixed-observation merit; it cannot be dropped away from stationarity.
theorem curvature (v q soc model m beta gamma : K)
    (a : m*v ≤ q) (b : -beta*v ≤ soc) (c : -gamma*v ≤ model) :
    (m-beta-gamma)*v ≤ q+soc+model := by grind
end Identifiability
#print axioms Identifiability.differential
#print axioms Identifiability.recover
#print axioms Identifiability.cross_weight
#print axioms Identifiability.onto_grid
#print axioms Identifiability.official_ceiling
#print axioms Identifiability.local_growth
#print axioms Identifiability.curvature
