import Std
open Lean.Grind

namespace NedoPolicy
variable {K : Type} [Field K] {ι : Type}

-- Index i ranges over vertex × Cartesian component. Use the restricted
-- coefficient space; no uniqueness is asserted for raw logits on a=0.
def synthesis (a c : ι → K) (i : ι) := a i * c i
def supported (a c : ι → K) := ∀ i, a i = 0 → c i = 0

theorem coefficient_unique (a c v : ι → K) (hc : supported a c)
    (hv : supported a v) (h : synthesis a c = synthesis a v) : c = v := by
  funext i
  by_cases hz : a i = 0
  · rw [hc i hz,hv i hz]
  have h1 := congrFun h i
  unfold synthesis at h1
  have hi := Field.mul_inv_cancel hz
  have ht : a i * (c i - v i) = 0 := by grind
  have hm : (a i * (a i)⁻¹)*(c i-v i) = (a i)⁻¹*(a i*(c i-v i)) := by grind
  grind

def total (xs : List ι) (f : ι → K) := (xs.map f).foldr (· + ·) 0
theorem metric_identity (xs : List ι) (a c v : ι → K) :
    total xs (fun i => (synthesis a c i - synthesis a v i)^2) =
    total xs (fun i => (a i)^2*(c i-v i)^2) := by
  have he : (fun i => (synthesis a c i - synthesis a v i)^2) =
      (fun i => (a i)^2*(c i-v i)^2) := by
    funext i
    unfold synthesis
    grind
  rw [he]

-- L,M are changes of length and energy. li=1/L, mi=1/M.
-- Applies to every current or historical force, using current reciprocal k.
theorem length_feature (g ik L M li mi : K) (hl : L*li=1) (hm : M*mi=1) :
    (M*li*g)*(L*L*mi*ik)=L*(g*ik) := by
  have h : M*li*L*L*mi = L*(M*mi)*(L*li) := by grind
  have he : M*li*L*L*mi=L := by grind
  grind

theorem dimensionless (x r L li : K) (h : L*li=1) :
    (L*x)*(li*r)=x*r := by grind

-- Reconstruct p/R from p/a, a/R, including the zero basis case.
theorem common_reference (p a ia ir : K) (h : a*ia=1 ∨ p=0) :
    (p*ia)*(a*ir)=p*ir := by
  rcases h with h|h
  · have he : (p*ia)*(a*ir)=p*(a*ia)*ir := by grind
    grind
  · grind

theorem invariant_policy {X : Type} (pi : X → ι → K) (a : ι → K)
    (x x' : X) (hx : x'=x) (L : K) (i : ι) :
    synthesis (fun j => L*a j) (pi x') i = L*synthesis a (pi x) i := by
  subst x'
  unfold synthesis
  grind

-- Full restricted quadratic gap. Use coordinates for arbitrary finite n
-- and an arbitrary coupled bilinear form H. Only the restricted
-- stationarity in this direction is required.
def quad2 (l aa : K) := 2*l+aa
theorem restricted_gap (l₀ dl aa cross₁ cross₂ dd : K)
    (sym : cross₁ = cross₂) (stat : dl+cross₁=0) :
    quad2 (l₀+dl) (aa+cross₁+cross₂+dd)-quad2 l₀ aa=dd := by
  unfold quad2
  grind

-- SOC inputs (gap, friction-displacement) have length units. Dual force
-- scales by M/L. sqrt(compliance) scales by L/sqrt(M).
theorem dual_scale (L li root force k : K) (h : L*li=1) :
    (L*k)*(root*root*li*force)=root*root*(k*force) := by
  have h1 : (L*k)*(root*root*li*force)=(L*li)*(root*root)*(k*force) := by grind
  grind

theorem contact_length (L li M mi c lam : K) (h : L*li=1) (hm : M*mi=1) :
    (L*L*mi*c)*(M*li*lam)=L*(c*lam) := by
  have ht : L*L*mi*M*li=L*(L*li)*(M*mi) := by grind
  have he : L*L*mi*M*li=L := by grind
  grind

-- d' = Ld, (A'd'-b') = (M/L)(Ad-b), SOC residual = sqrt(M) phi.
theorem joint_value (d ad b phi L li r : K) (h : L*li=1) :
    ((L*d)*((r*r*li)*ad-2*(r*r*li)*b)+(r*phi)^2) =
      r*r*(d*(ad-2*b)+phi^2) := by
  have h1 : L*(r*r*li)=r*r := by grind
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem unit_row_gauge (t : K) (ht : 0 < t) (hunit : t*t*1 = 1) : t=1 := by
  by_cases hn : t = 1
  · exact hn
  have hs := OrderedRing.sq_pos (show t-1≠0 by grind)
  have hp := OrderedRing.mul_pos hs (show 0<t+1 by grind)
  have hz : (t-1)^2*(t+1)=(t-1)*(t*t-1) := by grind
  have he : t*t=1 := by grind
  rw [hz, he] at hp
  grind

theorem observed_lower (m amin norm dd gap : K)
    (hm : 0<m) (ha : 0<amin) (hn : 0<norm)
    (hspd : m*(amin^2*norm) ≤ dd) (hgap : gap=dd) :
    0 < gap := by
  have hp := OrderedRing.mul_pos hm (OrderedRing.mul_pos
    (OrderedRing.sq_pos (show amin ≠ 0 by grind)) hn)
  grind
end NedoPolicy
#print axioms NedoPolicy.coefficient_unique
#print axioms NedoPolicy.metric_identity
#print axioms NedoPolicy.length_feature
#print axioms NedoPolicy.dimensionless
#print axioms NedoPolicy.common_reference
#print axioms NedoPolicy.invariant_policy
#print axioms NedoPolicy.restricted_gap
#print axioms NedoPolicy.dual_scale
#print axioms NedoPolicy.contact_length
#print axioms NedoPolicy.joint_value
#print axioms NedoPolicy.unit_row_gauge
#print axioms NedoPolicy.observed_lower

namespace Observed
open Lean.Grind
variable {K : Type} [Field K]
-- Sum of squared secant errors. xy, yy and ss stand for <s,y>, <y,y>, <s,s>
-- on the concatenated list of nonzero accepted movements within this frame.
def fit (ss xy yy t : K) := ss-2*xy*t+yy*t^2

theorem fit_gap (ss xy yy t a : K) (ha : yy*a=xy) :
    fit ss xy yy t-fit ss xy yy a=yy*(t-a)^2 := by
  unfold fit
  rw [← ha]
  grind

theorem response_scaling (xy yy a L M li mi : K)
    (ha : yy*a=xy) (hL : L*li=1) (hM : M*mi=1) :
    ((M*li)^2*yy)*(L^2*mi*a)=M*xy := by
  have h : ((M*li)^2*yy)*(L^2*mi*a)=
      (L*li)^2*(M*mi)*M*(yy*a) := by grind
  rw [h,hL,hM,ha]
  grind

-- A single positive, untruncated scalar secant gives the exact secant step.
theorem scalar_secant (s y a g : K) (hy : y ≠ 0) (ha : y*y*a=s*y) :
    (-a*g)*y= -s*g := by
  have hi := Field.mul_inv_cancel hy
  have hz : y*(y*a-s)=0 := by grind
  have he : (y*y⁻¹)*(y*a-s)=y⁻¹*(y*(y*a-s)) := by grind
  grind

-- For the explicit weight witness, v_j = -p/u, h_j = 2 sqrt(3/w),
-- a=u/2, all residual channels vanish. r is 1/sqrt(3w).
theorem classical (a h r w v p : K) (hp : v*(2*a)= -p)
    (hw : w*h*r=2) : a*(w*v*h*r)= -p := by
  have h1 : a*(w*v*h*r)=(w*h*r)*(a*v) := by grind
  rw [h1,hw]
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
-- Either the fit is interior or the upper bound is active. The code
-- separately defines the fallback for nonpositive and missing observations.
theorem guarded_unique (ss xy yy t a : K) (hy : 0 < yy) (hne : t ≠ a)
    (cond : yy*a=xy ∨ (yy*a ≤ xy ∧ t ≤ a)) :
    fit ss xy yy a < fit ss xy yy t := by
  have hp := OrderedRing.mul_pos hy (OrderedRing.sq_pos (show t-a≠0 by grind))
  have cross : 0 ≤ (xy-yy*a)*(a-t) := by
    rcases cond with h|⟨h1,h2⟩
    · rw [h]
      grind
    · exact OrderedRing.mul_nonneg (by grind) (by grind)
  have h : fit ss xy yy t-fit ss xy yy a =
      yy*(t-a)^2+2*((xy-yy*a)*(a-t)) := by
    unfold fit
    grind
  grind
end Observed
#print axioms Observed.fit_gap
#print axioms Observed.response_scaling
#print axioms Observed.scalar_secant
#print axioms Observed.classical
#print axioms Observed.guarded_unique

namespace Excitation
open Lean.Grind
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
    [Std.IsLinearOrder K] [OrderedRing K]

-- Coercivity is required on the *stack* of observed directions. The
-- estimates below are for a common perturbation in a linearized policy
-- with all recorded states held fixed.
theorem sum_curvature (xs : List (K × K)) (m : K)
    (h : ∀ p ∈ xs, m*p.1 ≤ p.2) :
    m*(xs.foldr (fun p acc => p.1+acc) 0) ≤
      xs.foldr (fun p acc => p.2+acc) 0 := by
  induction xs with
  | nil => simp; grind
  | cons x xs ih =>
    have h0 := h x (by simp)
    have hr := ih (fun y hy => h y (by simp [hy]))
    simp only [List.foldr_cons]
    have hd : m*(x.1+xs.foldr (fun p acc => p.1+acc) 0) =
      m*x.1+m*xs.foldr (fun p acc => p.1+acc) 0 := by grind
    rw [hd]
    grind

-- With a certified lower bound, a small quadratic gap bounds perturbation.
-- No positive global lower bound is inferred from rank alone.
theorem growth (normSq mu gap eps : K)
    (bound : mu*normSq ≤ 2*gap) (small : gap ≤ eps) :
    mu*normSq ≤ 2*eps := by grind

-- Sensitivity of one signed scalar response to observed residual changes.
-- Exact minimizer t is unique but the loss separation equals yy * delta^2.
omit [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem weak_observation (ss xy yy t delta eps : K)
    (stationary : yy*t=xy) (small : yy*delta^2 ≤ eps) :
    Observed.fit ss xy yy (t+delta)-Observed.fit ss xy yy t ≤ eps := by
  rw [Observed.fit_gap ss xy yy (t+delta) t stationary]
  have h : t+delta-t=delta := by grind
  rw [h]
  exact small
end Excitation
#print axioms Excitation.sum_curvature
#print axioms Excitation.growth
#print axioms Excitation.weak_observation
