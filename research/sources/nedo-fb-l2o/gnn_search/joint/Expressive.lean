import Stacked
open Lean.Grind
namespace Expressive
set_option maxHeartbeats 1200000
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
  [Std.IsLinearOrder K] [OrderedRing K] [DecidableLE K]
  {n m : Nat}

abbrev Table (n m : Nat) (K : Type) := Fin (n+1) → Fin (m+1) → K

-- At a physical edge with sender e1 and receiver (c,v,0), the change
-- in the first two components is obtained by subtracting the output
-- at zero weights. Bias/skip is held fixed. No empirical Jacobian.
def delta (c v A B : K) (i : Fin 3) :=
  let x := Observable.incoming c v
  Observable.node Observable.e1 x (fun _ => 0) (fun _ => 0) 0 A B 0 0 i - x i

-- The same two shared spline tables hit every prescribed first-order
-- pair on the product of knots. Geometry.realize_pair guarantees the
-- length constraints for each pair. Strict interior via Joint.interior.
theorem edge_onto (t : Fin (n+1) → K) (z : Fin (m+1) → K)
    (ht : Spline.Ordered t) (hz : Spline.Ordered z)
    (r c v : Table n m K)
    (rr : ∀ i j, 1 ≤ 2*r i j ∧ r i j ≤ 2)
    (hv : ∀ i j, 1 ≤ 4*v i j)
    (norm : ∀ i j, (c i j)^2+(v i j)^2=(r i j)^2)
    (targetX targetY : Table n m K) :
    ∃ A B : Table n m K, ∀ i j,
      let f := delta (c i j) (v i j) (Spline.bilinear t z A (t i) (z j))
        (Spline.bilinear t z B (t i) (z j))
      f 0=targetX i j ∧ f 1=targetY i j := by
  let g := fun i j => v i j / (1+(c i j)^2+(v i j)^2)
  let M := fun i j => c i j / 2 / (1+(c i j)^2+(v i j)^2)
  let B := fun i j => targetY i j / g i j
  let A := fun i j => targetX i j - M i j * B i j
  refine ⟨A,B,?_⟩
  intro i j
  have hg : 1 ≤ 20*g i j := (Geometry.factors (r i j) (c i j) (v i j)
    (rr i j).1 (rr i j).2 (norm i j) (hv i j)).1
  have inv := Field.mul_inv_cancel (show g i j ≠ 0 by grind)
  have e := Observable.cold (c i j) (v i j) 0 (A i j) (B i j) 0 0
  dsimp only at e ⊢
  rw [Spline.knot ht hz A,Spline.knot ht hz B]
  have ax : A i j+B i j*M i j=targetX i j := by unfold A;grind
  have ay : B i j*g i j=targetY i j := by unfold B;rw [Field.div_eq_mul_inv];grind
  unfold M at ax
  unfold g at ay
  unfold delta
  simp only [Observable.incoming] at *
  grind

-- This is not a bound on the number of functions nor a loss statement.
-- A differential with 113574 parameters cannot independently assign
-- 115200 scalar variations in a common observation family.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] [DecidableLE K] in
theorem official_ceiling
    (J : Fin (2*240^2) → Fin 113574 → K) :
    ¬ (∀ t : Fin (2*240^2) → K, ∃ v : Fin 113574 → K,
        ∀ i, CapacityRank.dot (J i) v=t i) := by
  intro onto
  have h := CapacityRank.onto_le J onto
  exact (by decide : ¬ 2*240^2 ≤ (113574 : Nat)) h
end Expressive
#print axioms Expressive.edge_onto
#print axioms Expressive.official_ceiling
