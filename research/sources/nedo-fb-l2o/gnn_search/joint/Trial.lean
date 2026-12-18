import L2O
open Lean.Grind
namespace Trial
variable {K : Type} [Field K]
-- Q(d)=1/2 d^T A d - b^T d, A fixed symmetric. Write C for post-trial SOC.
-- cross=v^T A d, lin=b^T v. No power of A is added by the readout.
theorem increments (bd dad C cross lin quad diff : K) :
    L2O.twiceMerit (bd+lin) (dad+2*cross+quad) (C+diff) -
      L2O.twiceMerit bd dad C = 2*(cross-lin)+quad+2*diff := by
  unfold L2O.twiceMerit;grind

-- Equivariance of contractions: M=energy, L=length, invL its reciprocal.
theorem scale (b d Ad M L invL : K) (h : L*invL=1) :
    (M*invL*b)*(L*d)=M*(b*d) ∧ (L*d)*(M*invL*Ad)=M*(d*Ad) := by grind

theorem dual (C g lam L M iL iM : K) (hl : L*iL=1) (hm : M*iM=1) :
    (L^2*iM*C)*(M*iL*lam)=L*(C*lam) ∧ (M*iL*lam)*(L*g)=M*(lam*g) := by
  have e : (L^2*iM*C)*(M*iL*lam)=L*(L*iL)*(M*iM)*(C*lam) := by grind
  rw [e,hl,hm];grind

-- Parameter gradient is linear in the upstream VJP on one observed state.
theorem pullback (x0 D m t ell : K) :
    ell*((x0+D*(m+t))-(x0+D*m))=(D*ell)*t := by grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
-- This is a conditional local growth result. The SOC remainder includes
-- the actual restored multipliers. No condition on Q alone establishes it.
theorem growth (D U m beta eta grad q2 deltaSOC gradSOC deltaMerit : K)
    (stationary : 0 ≤ grad+gradSOC)
    (design : eta*D ≤ U)
    (curv : m*U ≤ q2)
    (soc : -beta*U ≤ 2*(deltaSOC-gradSOC))
    (gap : 2*deltaMerit=2*grad+q2+2*deltaSOC)
    (strength : beta < m) :
    (m-beta)*eta*D ≤ 2*deltaMerit := by
  have := OrderedRing.mul_nonneg (show 0 ≤ m-beta by grind)
    (show 0 ≤ U-eta*D by grind)
  grind

theorem unique {P : Type} (loss : P → K) (ok : P → Prop) (norm : P → P → K)
    (pd : ∀ x y, x≠y → 0 < norm x y) (star : P) (valid : ok star)
    (m beta eta : K) (strength : beta < m) (excited : 0 < eta)
    (bound : ∀ p, ok p → (m-beta)*eta*norm p star ≤ 2*(loss p-loss star)) :
    L2O.VariationalUnique ok loss star := by
  have inv := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
  let mu := (m-beta)*eta/2
  have e : 2*mu=(m-beta)*eta := by unfold mu;rw [Field.div_eq_mul_inv];grind
  have hp := OrderedRing.mul_pos (show 0 < m-beta by grind) excited
  apply L2O.growth_unique ok loss norm star mu pd
  refine ⟨valid,by grind,?_⟩
  intro p h
  have b := bound p h
  rw [← e] at b
  grind

-- A legal unexcited ensemble: all current forces zero. The output for all
-- histories is fixed. A positive lower bound over raw parameters is impossible.
theorem flat (loss1 loss2 distance mu : K) (same : loss1=loss2)
    (distinct : 0 < distance) (positive : 0 < mu) :
    ¬ (mu*distance ≤ loss1-loss2) := by
  have := OrderedRing.mul_pos positive distinct
  grind

-- Bounding hidden parameters does not imply closed-loop stability.
-- In the scalar contact-free quadratic with b=-4*x, unit proxy, the
-- legal zero-table policy is d=b and x_next=-3*x.
theorem counterexample (x : K) (ne : x ≠ 0) :
    let b := -4*x
    let d := b
    x^2 < (x+d)^2 ∧ 0 < L2O.twiceMerit (b*d) (4*d^2) 0 := by
  have := OrderedRing.sq_pos ne
  dsimp only [L2O.twiceMerit];grind

-- A frozen history test must not promote simultaneous homogeneity to
-- separate homogeneity in force when the history has a real effect.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem memory_ray (f : K → K → K) (x h t : K) (ht : t≠0)
    (joint : f (t*x) (t*h)=t*f x h)
    (forceOnly : f (t*x) (t*h)=t*f x (t*h)) : f x (t*h)=f x h := by
  have := Field.mul_inv_cancel ht
  grind

end Trial
#print axioms Trial.increments
#print axioms Trial.dual
#print axioms Trial.growth
#print axioms Trial.unique
#print axioms Trial.flat
#print axioms Trial.counterexample
#print axioms Trial.memory_ray
