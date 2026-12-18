import Signal
import Margin
import Trial
import Stacked
open Lean.Grind
namespace Gradient
variable {K : Type} [Field K]

-- Realized directional derivative at any fixed observation. The output
-- contraction uses the ACTUAL cotangent, not a proxy score.
variable {I : Type}
theorem independent (L : List I) (adj old new act : I → K) (t : K)
    (dh : ∀ i, new i-old i=t*act i) :
    Stacked.sum L (fun i => adj i*(new i-old i)) =
    t * Stacked.sum L (fun i => adj i*act i) := by
  induction L with
  | nil => simp [Stacked.sum];grind
  | cons i L ih =>
    change adj i*(new i-old i)+Stacked.sum L _=t*(adj i*act i+Stacked.sum L _)
    rw [dh i,ih];grind

-- Linear weights on both channels. Translating just A,B,C by the same t
-- on every knot adds t times x at each incident edge; row sums are one.
theorem radial_response (L : List I) (w m n : I → K) (x t : K)
    (row : Stacked.sum L w=1) (step : ∀ i, n i-m i=t*x) :
    Stacked.sum L (fun i => w i*(n i-m i)) = t*x := by
  have mul (A : List I) : Stacked.sum A (fun i => w i*(n i-m i)) = Stacked.sum A w*(t*x) := by
    induction A with
    | nil => simp [Stacked.sum];grind
    | cons i a ih =>
      change w i*(n i-m i)+Stacked.sum a _=(w i+Stacked.sum a w)*(t*x)
      rw [step i,ih];grind
  rw [mul,row];grind

-- An observation on the entire past cannot be replaced by a single one.
theorem local_null (S F R J a g b c d e : K) :
    Signal.numerator S F R J (a+d*F) g (b-d*S) c e =
      Signal.numerator S F R J a g b c e := by unfold Signal.numerator;grind

-- Signed history is normalized locally before the edge exchange. If
-- s_i=t*x_i, dot(x_i,s_i)=t||x_i||², scale=max(1,|t|).
-- J_i/||x_i|| is common across sites including zero-force endpoints.
theorem aligned (scale t l r j k : K)
    (_hs : scale≠0) (hl : j*(scale*l)=t*l^2) (hr : k*(scale*r)=t*r^2)
    (zl : l=0 → j=0) (zr : r=0 → k=0) :
    (j+k)*scale=t*(l+r) := by
  have jx : j*scale=t*l := by
    by_cases h : l=0
    · rw [zl h,h];grind
    have := Field.mul_inv_cancel h
    grind
  have kx : k*scale=t*r := by
    by_cases h : r=0
    · rw [zr h,h];grind
    have := Field.mul_inv_cancel h
    grind
  grind

-- Equal plus response implies that relative messages do not create a
-- mean component. This is the pairwise identity used by the graph sum.
theorem mean_mode (x y plus minus : K) :
    Signal.pair x y plus minus + Signal.pair y x plus minus=2*plus*(x+y) := by
  unfold Signal.pair;grind

-- The third witness (material family) gives a genuine neighbor-dependent
-- operator with bounded residual, in arbitrary mixtures of relative modes.
variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
theorem edge_residual (x y l u v : K)
    (hu : 64*(1-l*u)^2 ≤ 1) (hv : 64*(1-l*v)^2 ≤ 1) :
    64*((2*x-l*Signal.pair x y u v)^2+(2*y-l*Signal.pair y x u v)^2)
    ≤ 4*(x^2+y^2) := by
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-64*(1-l*u)^2 by grind) (Geometry.nn (x+y))
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-64*(1-l*v)^2 by grind) (Geometry.nn (x-y))
  unfold Signal.pair;grind

-- Sum first over the receivers, then use symmetry W_ij=W_ji and row sums.
theorem weighted_jensen (L : List I) (w a : I → K) (m : K)
    (pos : ∀ i, 0 ≤ w i) (row : Stacked.sum L w=1)
    (mean : Stacked.sum L (fun i => w i*a i)=m) :
    m^2 ≤ Stacked.sum L (fun i => w i*(a i)^2) := by
  have bound (R : List I) :
      0 ≤ Stacked.sum R (fun i => w i*(a i)^2)
      -2*m*Stacked.sum R (fun i => w i*a i)+m^2*Stacked.sum R w := by
    induction R with
    | nil => simp [Stacked.sum];grind
    | cons i R ih =>
      change 0 ≤ (w i*a i^2+Stacked.sum R _) - 2*m*(w i*a i+Stacked.sum R _)+m^2*(w i+Stacked.sum R w)
      have := OrderedRing.mul_nonneg (pos i) (Geometry.nn (a i-m))
      grind
  have h := bound L
  rw [row,mean] at h;grind

-- Reverse-mode bound via duality with all parameter signs. X and U are
-- the norms of x and the upstream vector. L1 is the parameter VJP norm.
theorem adjoint_bound (X U L1 Y : K) (nonneg : 0 ≤ U)
    (op : Y ≤ 3*X) (pair : L1 ≤ U*Y) : L1 ≤ 3*X*U := by
  have := OrderedRing.mul_nonneg nonneg (show 0 ≤ 3*X-Y by grind)
  grind

-- Coefficient response to a nonzero signed change J flips inside the
-- common material witness whenever the relative residual is nonzero.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem turn (x y u v : K) (hd : u≠v) (hy : y≠0) :
    Signal.pair x y u v≠Signal.pair x 0 u v := by
  have := Field.mul_inv_cancel (show u-v≠0 by grind)
  have := Field.mul_inv_cancel hy
  unfold Signal.pair;grind
end Gradient
#print axioms Gradient.independent
#print axioms Gradient.radial_response
#print axioms Gradient.aligned
#print axioms Gradient.mean_mode
#print axioms Gradient.edge_residual
#print axioms Gradient.weighted_jensen
#print axioms Gradient.adjoint_bound
#print axioms Gradient.turn
