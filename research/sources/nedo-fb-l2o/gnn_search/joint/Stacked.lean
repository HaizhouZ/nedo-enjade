import Joint
open Lean.Grind
namespace Stacked
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K] {I : Type}
set_option maxHeartbeats 1200000
-- Include the true raw output differences, before subtracting the shared
-- skip term. The cost of the shared intercept is explicit, not ignored.
theorem per_edge (a b p c v m g x y : K) (hg : 1 ≤ 20*g) (hm : m^2 ≤ 1)
    (length : c^2+v^2 ≤ 4) (hx : x=p*c+a+m*b) (hy : y=p*v+g*b) :
    a^2+b^2 ≤ 2400*(x^2+y^2)+9600*p^2 := by
  have h := Geometry.lower a b m g hg hm
  rw [show a+m*b=x-p*c by grind, show g*b=y-p*v by grind] at h
  have := Geometry.nn (x+p*c)
  have := Geometry.nn (y+p*v)
  have := OrderedRing.mul_nonneg (Geometry.nn p) (show 0 ≤ 4-c^2-v^2 by grind)
  grind

def sum (L : List I) (v : I → K) := L.foldr (fun i s => v i+s) 0

theorem stacked (L : List I) (p : K) (a b : I → K)
    (per : ∀ i, a i ≤ 2400*b i+9600*p^2) :
    sum L a ≤ 2400*sum L b + 9600*sum L (fun _ => p^2) := by
  induction L with
  | nil => simp [sum];grind
  | cons i L ih =>
    change a i + sum L a ≤ 2400*(b i + sum L b)+9600*(p^2+sum L _)
    have := per i
    grind

-- If the direct probe is included just once, use n equal to the number of
-- spatial observations. The worst-case growth certificate weakens with n.
theorem total (S T ds dt n p : K) (h : 1 ≤ n) (ns : 0 ≤ ds) (nt : 0 ≤ dt)
    (spatial : S ≤ 2400*ds+9600*n*p^2) (memory : 4*T ≤ 25*dt) :
    p^2+S+T ≤ (1+9600*n)*(p^2+ds+dt) := by
  have := OrderedRing.mul_nonneg (show 0 ≤ n-1 by grind) (show 0 ≤ ds+dt by grind)
  grind

-- Drop unobserved freedom only if one explicitly changes the equivalence
-- relation. A historical coefficient cannot be determined by a cold input.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem blind (a u : Frobenius.Vec K) (p A B e f g h : K) :
    Observable.node a u (fun _ => 0) (fun _ => 0) p A B e f =
    Observable.node a u (fun _ => 0) (fun _ => 0) p A B g h := by
  funext i
  simp [Observable.node,Frobenius.fuse_zero_history]
  all_goals grind

-- Any bias which is added before a centering operation is invisible in that direction.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem offset (x mean t : K) : (x+t)-(mean+t)=x-mean := by grind
end Stacked
#print axioms Stacked.per_edge
#print axioms Stacked.stacked
#print axioms Stacked.total
#print axioms Stacked.blind
#print axioms Stacked.offset
