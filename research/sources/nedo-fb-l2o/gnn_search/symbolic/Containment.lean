import Std
open Lean.Grind

/- This file has no torch runtime, random weights or probe dataset.
   An official block is a black box parameterized by B. A full slot in
   the Python module literally instantiates the same upstream block.
   The norm width and epsilon stay fixed. The only other slots are
   residuals which can be specialized to identity. -/
namespace Capacity

inductive Op where
| full | diag | localMLP
deriving DecidableEq, Repr

def count : List Op → Nat
  | [] => 0
  | .full :: t => 1 + count t
  | _ :: t => count t

variable {B H : Type}
-- A copied full slot has an independent parameter, with none denoting
-- its all-zero residual specialization. Added slots take residual maps.
inductive Bound (B H : Type) where
| copy : B → Bound B H
| zero : Op → Bound B H

def bind : List Op → List B → List (Bound B H)
  | [], _ => []
  | .full :: t, p :: ps => .copy p :: bind t ps
  | k :: t, ps => .zero k :: bind t ps

def kind : Bound B H → Op
  | .copy _ => .full
  | .zero op => op

theorem layout (arch : List Op) (ps : List B) :
    (bind (H:=H) arch ps).map kind = arch := by
  induction arch generalizing ps with
  | nil => rfl
  | cons k t ih => cases k <;> cases ps <;> simp [bind,kind,ih]

def run (block : B → H → H) : List (Bound B H) → H → H
  | [], h => h
  | .copy p :: rest, h => run block rest (block p h)
  | .zero _ :: rest, h => run block rest h

theorem preserve (block : B → H → H) (arch : List Op) (ps : List B)
    (fits : ps.length ≤ count arch) (h : H) :
    run block (bind arch ps) h = ps.foldl (fun x p => block p x) h := by
  induction arch generalizing ps h with
  | nil =>
    cases ps with
    | nil => rfl
    | cons p ps => simp [count] at fits
  | cons k t ih =>
    cases k with
    | full =>
      cases ps with
      | nil => exact ih [] (by simp) h
      | cons b bs =>
        simp only [count,List.length_cons] at fits
        exact ih bs (by omega) (block b h)
    | diag => exact ih ps fits h
    | localMLP => exact ih ps fits h

-- Zero extension of the first affine map, for ANY matrix and bias.
variable {K : Type} [Field K]
def dot (a b : List K) := (a.zip b).foldr (fun p r => p.1*p.2+r) 0
theorem extend_row (a x v : List K) (len : a.length = x.length) :
    dot (a ++ List.replicate v.length 0) (x ++ v) = dot a x := by
  induction a generalizing x with
  | nil =>
    have hx : x = [] := by cases x <;> simp_all
    subst x
    simp only [List.nil_append]
    induction v with
    | nil => rfl
    | cons x t ih =>
      simp only [List.length_cons,List.replicate_succ,dot,List.zip_cons_cons,
        List.foldr_cons,Semiring.zero_mul]
      change 0 + dot (List.replicate t.length 0) t = _
      rw [ih]
      change (0:K)+0=0
      grind
  | cons a as ih =>
    cases x with
    | nil => simp at len
    | cons y ys =>
      have hh := ih ys (by simpa using len)
      change a*y + dot (as ++ List.replicate v.length 0) (ys ++ v) = a*y + dot as ys
      rw [hh]

-- Zero weights and biases in the last projections suffice for exact bypass.
theorem two_skips (u a b : K) : (u + 0*a) + 0*b = u := by grind

structure Encoder (K : Type) where
  weights : Fin 96 → List K
  bias : Fin 96 → K

def encode (p : Encoder K) (x : List K) (j : Fin 96) :=
  dot (p.weights j) x + p.bias j

def embed (p : Encoder K) (r : Nat) : Encoder K :=
  ⟨fun i => p.weights i ++ List.replicate r 0, p.bias⟩

-- All vertices use the same encoder. Later operations include the full
-- SiLU, projection, both output heads and the updated optimizer history.
-- They are universally quantified because they are literally unchanged.
theorem forward {Y : Type} {n : Nat} (p : Encoder K)
    (x z : Fin n → List K) (r : Nat)
    (hw : ∀ j, (p.weights j).length=9) (hx : ∀ i, (x i).length=9)
    (hz : ∀ i, (z i).length=r)
    (rest : (Fin n → Fin 96 → K) → H)
    (block : B → H → H) (read : H → Y)
    (arch : List Op) (ps : List B) (fits : ps.length ≤ count arch) :
    read (run block (bind arch ps)
      (rest (fun i => encode (embed p r) (x i ++ z i)))) =
    read (ps.foldl (fun h b => block b h)
      (rest (fun i => encode p (x i)))) := by
  have eq : (fun i => encode (embed p r) (x i ++ z i)) = (fun i => encode p (x i)) := by
    funext i j
    unfold encode embed
    dsimp only
    have row := extend_row (p.weights j) (x i) (z i) (by rw [hw,hx])
    rw [hz] at row
    rw [row]
  rw [eq,preserve block arch ps fits]

-- Strict separation through a current-load observation on a cold ray.
-- e is a positive reference length and k positive scalar stiffness.
-- The nine original coordinates are identical at b and 2b in exact
-- arithmetic away from the floating-point floor. A scale-blind function
-- cannot simultaneously satisfy a nonzero degree-one response.
theorem incompatible (a b : K) (same : b=a) (hom : b=2*a) : a=0 := by grind

theorem load_channel (g k e : K) (hg : g≠0) (hk : k≠0) (he : e≠0) :
    (2*g/k)/e ≠ (g/k)/e := by
  have hi := Field.mul_inv_cancel hk
  have hj := Field.mul_inv_cancel he
  intro h
  have h1 := congrArg (fun t => (t*e)*k) h
  simp only [Field.div_eq_mul_inv] at h1
  grind

-- The extra coordinates allow a nonconstant response, but selecting zero
-- extra columns still recovers the original blind function.
theorem absolute_witness [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K]
    [OrderedRing K] (g : K) (hg : 0 < g)
    (act : K → K) (at0 : act 0 = 0) (pos : ∀ x, 0 < x → 0 < act x) :
    act (2*g-g) ≠ act (g-g) := by
  have h := pos (2*g-g) (by grind)
  rw [show g-g=0 by grind,at0]
  grind
end Capacity
#print axioms Capacity.layout
#print axioms Capacity.preserve
#print axioms Capacity.forward
#print axioms Capacity.incompatible
#print axioms Capacity.load_channel
#print axioms Capacity.absolute_witness
