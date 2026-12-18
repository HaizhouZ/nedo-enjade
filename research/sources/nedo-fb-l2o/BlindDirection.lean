import Std
open Lean.Grind

namespace BlindDirection
variable {K : Type} [Field K]

-- Only track coordinates 2 and 3. Each channel mixing stage preserves equality.
def mix (xs : List (K × K × K)) : K × K :=
  xs.foldr (fun p a => (p.1*p.2.1+a.1, p.1*p.2.2+a.2)) (0,0)

theorem tied (xs : List (K × K × K)) (h : ∀ p ∈ xs, p.2.1=p.2.2) :
    (mix xs).1=(mix xs).2 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have h0 := h x (by simp)
    have hr := ih (fun y hy => h y (by simp [hy]))
    change x.1*x.2.1+(mix xs).1=x.1*x.2.2+(mix xs).2
    rw [h0,hr]

-- For the first shared example let x=(u,v,w)/12. Twice [u,v,w]^T A [u,v,w]
-- is 576 times the quadratic objective. The omitted quartic and slack terms
-- are nonnegative. With d2=d3 the scaled difference v-w always remains 4.
def scaled (u v w : K) :=
  4*u^2+4*u*v+4*u*w+7*v^2+2*v*w+3*w^2

theorem identity (u v w : K) (h : v-w=4) :
    scaled u v w = 24+4*(u+v-2)^2+8*(v-1)^2 := by
  have hw : w=v-4 := by grind
  rw [hw]
  unfold scaled
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem first_example (a b c : K) (h : b=c) :
    24 ≤ scaled (4+a) (-2+b) (-6+c) := by
  rw [identity _ _ _ (by grind)]
  have hs (x : K) : 0 ≤ x^2 := by
    by_cases hx : x=0
    · rw [hx]; grind
    · have := OrderedRing.sq_pos hx
      grind
  have h1 := hs (4+a+(-2+b)-2)
  have h2 := hs (-2+b-1)
  grind
end BlindDirection
#print axioms BlindDirection.tied
#print axioms BlindDirection.first_example
