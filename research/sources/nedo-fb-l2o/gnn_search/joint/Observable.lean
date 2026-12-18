import Frobenius
import Rank
import L2O

/- One-hop witnesses on a free triangle. Fix the two senders equal and read
   the receiver. No other vertex states are queried. Witnesses concern the
   tensor domain and do not imply excitation by a particular simulator. -/
open Lean.Grind Frobenius
namespace Observable
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K]
set_option maxHeartbeats 1400000

-- A knot t∈[1/3,2/3] can be reached with r=t/(1-t).
theorem realize (t : K) (lo : 1 ≤ 3*t) (hi : 3*t ≤ 2) :
    let r := t/(1-t)
    1 ≤ 2*r ∧ r ≤ 2 ∧ r/(1+r)=t := by
  let r := t/(1-t)
  have e : r*(1-t)=t := by
    have := Field.mul_inv_cancel (show 1-t≠0 by grind)
    unfold r;rw [Field.div_eq_mul_inv];grind
  have l : 1 ≤ 2*r := by
    by_cases ok : 1 ≤ 2*r
    · exact ok
    have := OrderedRing.mul_pos (show 0 < 1-2*r by grind) (show 0 < 1-t by grind)
    grind
  have h : r ≤ 2 := by
    by_cases ok : r ≤ 2
    · exact ok
    have := OrderedRing.mul_pos (show 0 < r-2 by grind) (show 0 < 1-t by grind)
    grind
  refine ⟨l,h,?_⟩
  have := Field.mul_inv_cancel (show 1+r≠0 by grind)
  change r/(1+r)=t
  have e' : r=t*(1+r) := by grind
  calc
    _ = (t*(1+r))*(1+r)⁻¹ := by rw [Field.div_eq_mul_inv];grind
    _ = t := by grind

def gain (r : K) := r/(1+r^2)

theorem observable_gain (r : K) (l : 1 ≤ 2*r) (h : r ≤ 2) :
    2 ≤ 5*gain r := by
  have pos : 0 < 1+r^2 := by have : 0 ≤ r^2 := OrderedRing.sq_nonneg;grind
  have inv := Field.mul_inv_cancel (show 1+r^2 ≠ 0 by grind)
  have eq : gain r * (1+r^2)=r := by unfold gain;rw [Field.div_eq_mul_inv];grind
  have := OrderedRing.mul_nonneg (show 0 ≤ 2*r-1 by grind) (show 0 ≤ 2-r by grind)
  by_cases ok : 2 ≤ 5*gain r
  · exact ok
  have := OrderedRing.mul_pos (show 0 < 2-5*gain r by grind) pos
  grind

-- The free directions e1,e2,e3 provide three distinct simultaneous readings.
def e1 : Vec K := fun i => if i=0 then 1 else 0
def e2 (r : K) : Vec K := fun i => if i=1 then r else 0
def e3 (r : K) : Vec K := fun i => if i=2 then r else 0

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem orthogonal (r s : K) :
    fuse e1 (e2 r)=e2 (gain r) ∧ fuse e1 (e3 s)=e3 (gain s) := by
  constructor <;> funext i <;> have hi : i=0 ∨ i=1 ∨ i=2 := by omega
  all_goals
    rcases hi with rfl|rfl|rfl <;>
      simp [fuse, sq, dot, e1, e2, e3, gain] <;> grind

-- A shared node sees its local history and one mean of edge messages.
-- Identical senders make that mean exactly the message in the following expression.
def node (a u h s : Vec K) (p A0 A1 B1 B2 : K) (i : Fin 3) :=
    (1+p)*u i+A0*a i+A1*fuse a u i+B1*fuse u h i+B2*fuse u s i

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem direct (p a b c d : K) :
    node (fun _ => 0) e1 (fun _ => 0) (fun _ => 0) p a b c d 0 - 1=p := by
  simp [node,fuse_zero_current,fuse_zero_history,e1]
  all_goals grind

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem history (r t p a b c d : K) :
    let y := node (fun _ => 0) e1 (e2 r) (e3 t) p a b c d
    y 1=gain r*c ∧ y 2=gain t*d := by
  obtain ⟨u,v⟩ := orthogonal r t
  dsimp only
  unfold node
  rw [u,v,fuse_zero_current]
  simp [e1,e2,e3]
  all_goals grind

def incoming (u v : K) : Vec K := fun i => if i=0 then u else if i=1 then v else 0
theorem cold (u v p a b c d : K) :
    let y := node e1 (incoming u v) (fun _ => 0) (fun _ => 0) p a b c d
    let D := 1+u^2+v^2
    y 0-(1+p)*u = a+b*(u/2/D) ∧ y 1-(1+p)*v=b*(v/D) := by
  dsimp only
  unfold node
  rw [fuse_zero_history]
  have : 2*(2:K)⁻¹=1 := Field.mul_inv_cancel (by grind)
  have eq : 1+u^2+v^2=1+(u*u+v*v) := by grind
  rw [eq]
  simp [fuse,sq,dot,e1,incoming, Field.div_eq_mul_inv]
  all_goals grind

-- A single list of observable actions suffices for all parameters,
-- after subtracting the independently observed local response and removing the off-diagonal.
-- eta ≥ 2/5 applies to the history channels. The edge block is handled in Geometry.lean.
variable {I : Type}
def obs (eta w : I → K) (i : I) := eta i*w i

theorem separated (eta : I → K) (lo : ∀ i, 2 ≤ 5*eta i)
    (w v : I → K) (same : obs eta w=obs eta v) : w=v := by
  funext i
  have h := congrFun same i
  unfold obs at h
  have l := lo i
  have inv := Field.mul_inv_cancel (show eta i≠0 by grind)
  grind

theorem onto (eta : I → K) (lo : ∀ i, 2 ≤ 5*eta i) (change : I → K) :
    ∃ step, obs eta step = change := by
  refine ⟨fun i => change i/eta i, ?_⟩
  funext i
  have l := lo i
  have := Field.mul_inv_cancel (show eta i≠0 by grind)
  unfold obs
  dsimp only
  rw [Field.div_eq_mul_inv]
  grind

theorem lower (eta z : K) (lo : 2 ≤ 5*eta) :
    4*z^2 ≤ 25*(eta*z)^2 := by
  have := OrderedRing.mul_nonneg (OrderedRing.mul_nonneg
    (show 0 ≤ 5*eta-2 by grind) (show 0 ≤ 5*eta+2 by grind))
    (show 0 ≤ z^2 from OrderedRing.sq_nonneg)
  grind

def energy (idx : List I) (w : I → K) := idx.foldr (fun i b => (w i)^2+b) 0

theorem quantitative (eta : I → K) (lo : ∀ i, 2 ≤ 5*eta i)
    (idx : List I) (diff : I → K) :
    4*energy idx diff ≤ 25*energy idx (obs eta diff) := by
  induction idx with
  | nil => simp [energy];grind
  | cons i l ih =>
    change 4*((diff i)^2+energy l diff) ≤ 25*((eta i*diff i)^2+energy l (obs eta diff))
    have := lower (eta i) (diff i) (lo i)
    grind

-- Unit impulses in the unsaturated relative interior are tangent directions.
-- No claim is made about extrapolating this local witness to the whole box.
theorem interior (a b radius : K) (_hr : 0 < radius) (ha : -radius ≤ a ∧ a ≤ radius)
    (hb : -radius ≤ b ∧ b ≤ radius) : -(2*radius) ≤ a-b ∧ a-b ≤ 2*radius := by grind

theorem capacity : (113574 : Nat) < 2*240^2 := by decide
end Observable
#print axioms Observable.cold
#print axioms Observable.orthogonal
#print axioms Observable.separated
#print axioms Observable.onto
#print axioms Observable.quantitative
