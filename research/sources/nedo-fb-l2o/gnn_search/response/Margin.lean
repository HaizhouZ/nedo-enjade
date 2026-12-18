import Modes
open Lean.Grind
namespace Margin
set_option maxHeartbeats 1600000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]

-- Optional check at fixed graph, stiffness and history. The remainder is
-- signed. L bounds the incident table slope on both axes; M bounds the
-- entries relative to a material-dependent reference a. These bounds
-- are computed from the model, not prescribed before the search.
theorem edge (dx L M gate spatial fdelta sdelta total msg : K)
    (g : gate ≤ 3*L*dx) (s : spatial ≤ 2*M*dx)
    (f : fdelta ≤ 2*M*dx) (j : sdelta ≤ 2*M*dx)
    (q : total ≤ gate+spatial+fdelta+sdelta)
    (tri : msg ≤ M*dx+total) : msg ≤ (3*L+7*M)*dx := by grind

theorem pair_lower (x y a b m : K) (ha : m ≤ a) (hb : m ≤ b) :
    2*m*(x^2+y^2) ≤ a*(x+y)^2+b*(x-y)^2 := by
  have := OrderedRing.mul_nonneg (show 0 ≤ a-m by grind) (Geometry.nn (x+y))
  have := OrderedRing.mul_nonneg (show 0 ≤ b-m by grind) (Geometry.nn (x-y))
  grind

-- At fixed history, sum this across pairs with the symmetric weights.
-- x,y are the lengths of the two endpoint increments. E is the inner
-- product of the remainder with the increments.
theorem pair_error (x y M L E : K) (hm : 0 ≤ M) (hl : 0 ≤ L)
    (err : E ≤ (3*L+7*M)*(x+y)^2) :
    E ≤ (6*L+14*M)*(x^2+y^2) := by
  have := OrderedRing.mul_nonneg (show 0 ≤ 3*L+7*M by grind) (Geometry.nn (x-y))
  grind

-- If the scalar product <delta x,delta y> has this computed lower
-- bound, nonzero changes in force cannot be invisible. No fixed floor.
theorem lower (D response bulk err localErr mu side : K)
    (sp : mu*D ≤ bulk-err) (loc : localErr ≤ side*D)
    (tri : bulk-err-localErr ≤ response) :
    (mu-side)*D ≤ response := by grind

-- The expression min(a+,a-)-14M is concave in the linearly
-- interpolated material coefficients. L and the history bound are constant.
theorem material_segment (p a b A B m n M lower : K)
    (h : 0 ≤ p ∧ p ≤ 1)
    (ha : lower ≤ a-14*m) (hb : lower ≤ b-14*n)
    (ia : A=(1-p)*a+p*b) (ib : B=(1-p)*m+p*n) (ub : M ≤ B) :
    lower ≤ A-14*M := by
  have := OrderedRing.mul_nonneg h.1 (show 0 ≤ b-14*n-lower by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-p by grind) (show 0 ≤ a-14*m-lower by grind)
  grind

-- ONE simultaneous construction (no oracle in the architecture).
-- a=piecewise linear response, B=C=31a/32, E=a/32.
-- This meets strict positivity, uses signed feedback and has margin a/8.
theorem witness (a b c e : K) (ha : 0 < a)
    (hb : 32*b=31*a) (hc : 32*c=31*a) (he : 32*e=a) :
    0 < b ∧ 0 < e ∧ e < c ∧ 8*(a-14*(a-c+e))=a ∧ 0 < a-14*(a-c+e) := by grind

-- This result does not require F=kR. The physical linear problem still
-- needs the material law k=9-8*rho; k is never an input to the GNN.
theorem blend (S F R J a b c e u : K)
    (hs : 0 < S) (hf : 0 ≤ F) (hr : 0 ≤ R) (hj : -R ≤ J ∧ J ≤ R)
    (ha : 0 < a) (hb : 32*b=31*a) (hc : 32*c=31*a) (he : 32*e=a)
    (mix : (S+F+R)*u=S*a+F*b+R*c+J*e) :
    15*a ≤ 16*u ∧ u ≤ a := by
  have T : 0 < S+F+R := by grind
  have id : 32*((S+F+R)*u)=32*(S+F+R)*a-(F+R-J)*a := by
    rw [mix]
    rw [show 32*(S*a+F*b+R*c+J*e)=32*S*a+F*(32*b)+R*(32*c)+J*(32*e) by grind,hb,hc,he]
    grind
  have := OrderedRing.mul_nonneg (show 0 ≤ F+R-J by grind) (show 0 ≤ a by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 2*S+F+R+J by grind) (show 0 ≤ a by grind)
  constructor
  · by_cases h : 15*a ≤ 16*u
    · exact h
    have := OrderedRing.mul_pos T (show 0 < 15*a-16*u by grind)
    grind
  · by_cases h : u ≤ a
    · exact h
    have := OrderedRing.mul_pos T (show 0 < u-a by grind)
    grind

theorem common_policy (j k lo hi a S F R J b c e u : K)
    (hj : 1 ≤ j) (lk : j ≤ k) (hk : k ≤ j+1)
    (hl : j*lo=1) (hh : (j+1)*hi=1)
    (ha : a=(j+1-k)*lo+(k-j)*hi)
    (hs : 0 < S) (hf : 0 ≤ F) (hr : 0 ≤ R) (sgn : -R ≤ J ∧ J ≤ R)
    (pa : 0 < a) (hb : 32*b=31*a) (hc : 32*c=31*a) (he : 32*e=a)
    (mix : (S+F+R)*u=S*a+F*b+R*c+J*e) :
    64*(1-k*u)^2 ≤ 1 := by
  have h := Modes.interpolation j k lo hi a hj lk hk hl hh ha
  have m := blend S F R J a b c e u hs hf hr sgn pa hb hc he mix
  have := OrderedRing.mul_nonneg (show 0 ≤ k by grind) (show 0 ≤ 16*u-15*a by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ k by grind) (show 0 ≤ a-u by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ 1-8*(1-k*u) by grind)
    (show 0 ≤ 1+8*(1-k*u) by grind)
  grind
end Margin
#print axioms Margin.edge
#print axioms Margin.pair_lower
#print axioms Margin.pair_error
#print axioms Margin.lower
#print axioms Margin.material_segment
#print axioms Margin.witness
#print axioms Margin.blend
#print axioms Margin.common_policy
