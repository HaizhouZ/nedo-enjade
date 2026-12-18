import L2O
open Lean.Grind
namespace Identify
set_option maxHeartbeats 1200000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem square (x : K) : 0 ≤ x^2 := OrderedRing.sq_nonneg

-- Positive simplex rows (2,1,1)/4 and permutations. For power=1/2
-- they are realized by physical proportions (4,1,1)/6 and permutations.
-- All arguments are differences of parameters or outputs. Clear denominators.
theorem simplex (a b c : K) :
    a^2+b^2+c^2 ≤ (2*a+b+c)^2+(a+2*b+c)^2+(a+b+2*c)^2 := by
  have h := square (a+b+c)
  have hi : (2*a+b+c)^2+(a+2*b+c)^2+(a+b+2*c)^2 =
    a^2+b^2+c^2+5*(a+b+c)^2 := by grind
  rw [hi]
  grind

structure Triple (K : Type) where
  x : K
  y : K
  z : K
def energy (v : Triple K) := v.x^2+v.y^2+v.z^2
def mix (v : Triple K) : Triple K :=
  ⟨2*v.x+v.y+v.z,v.x+2*v.y+v.z,v.x+v.y+2*v.z⟩
abbrev Mat (K : Type) := Triple (Triple K)
def mass (w : Mat K) := energy w.x + energy w.y + energy w.z
def rows (w : Mat K) : Mat K := ⟨mix w.x,mix w.y,mix w.z⟩
def transpose (w : Mat K) : Mat K :=
  ⟨⟨w.x.x,w.y.x,w.z.x⟩,⟨w.x.y,w.y.y,w.z.y⟩,⟨w.x.z,w.y.z,w.z.z⟩⟩

theorem rows_lower (w : Mat K) : mass w ≤ mass (rows w) := by
  have h (v : Triple K) : energy v ≤ energy (mix v) := simplex _ _ _
  unfold rows mass
  have := h w.x
  have := h w.y
  have := h w.z
  grind

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem trans_norm (w : Mat K) : mass (transpose w) = mass w := by
  simp [mass,transpose,energy]
  grind

theorem edges (w : Mat K) : mass w ≤ mass (rows (transpose (rows w))) := by
  have h1 := rows_lower w
  have h2 := rows_lower (transpose (rows w))
  rw [trans_norm] at h2
  grind

-- B has a learned diagonal and one shared off-diagonal. No duplicating
-- a parameter in its own norm. Each tied weight appears at least once.
def tie (v : Triple K) (r : K) : Mat K :=
  ⟨⟨v.x,r,r⟩,⟨r,v.y,r⟩,⟨r,r,v.z⟩⟩
theorem tied (v : Triple K) (r : K) :
    energy v + r^2 ≤ mass (tie v r) := by
  have := square r
  simp only [mass,energy,tie]
  grind

-- On the path 1--2--3 put x=(1,0,0) at vertex 1 and zero elsewhere,
-- no history. P21=1/sqrt(2), (P²)11=(P²)31=1/2.
-- Endpoint outputs are (4a+c)/16 and c/16, a,c rows of mix.
theorem endpoints (a c : K) : a^2+c^2 ≤ 2*((4*a+c)^2+c^2) := by
  have := square a
  have h2 := square (8*a+3*c)
  have eq : 3*(2*((4*a+c)^2+c^2)-(a^2+c^2))=(8*a+3*c)^2+29*a^2 := by grind
  grind

def ends (a c : Triple K) :=
  (4*a.x+c.x)^2+c.x^2+(4*a.y+c.y)^2+c.y^2+(4*a.z+c.z)^2+c.z^2

theorem path_lower (a c : Triple K) :
    energy a + energy c ≤ 2 * ends (mix a) (mix c) := by
  have h (v : Triple K) : energy v ≤ energy (mix v) := simplex _ _ _
  have ha := h a
  have hc := h c
  have aux (u v : Triple K) : energy u + energy v ≤ 2*ends u v := by
    have := endpoints u.x v.x
    have := endpoints u.y v.y
    have := endpoints u.z v.z
    unfold energy ends
    grind
  have := aux (mix a) (mix c)
  grind

-- Nine crossed experiments, including all three receiver types for
-- each sender. Midpoint outputs are entries of mix B mixᵀ / (32 sqrt 2).
-- Thus 2048 times the sum of squared action differences equals:
def scaledObservations (a c : Triple K) (w : Mat K) :=
  24 * ends (mix a) (mix c) + mass (rows (transpose (rows w)))
theorem quantitative (a c : Triple K) (w : Mat K) :
    energy a + energy c + mass w ≤ scaledObservations a c w := by
  have he := edges w
  have hp := path_lower a c
  have hn (v : Triple K) : 0 ≤ energy v := by
    have := square v.x
    have := square v.y
    have := square v.z
    unfold energy
    grind
  have := hn a
  have := hn c
  unfold scaledObservations
  grind
theorem quantitative_tied (a c v : Triple K) (r : K) :
    energy a + energy c + energy v + r^2 ≤ scaledObservations a c (tie v r) := by
  have := quantitative a c (tie v r)
  have := tied v r
  grind
end Identify
#print axioms Identify.quantitative
#print axioms Identify.quantitative_tied
