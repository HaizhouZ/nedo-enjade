import Std
open Lean.Grind

/- Public contract for the architecture search. All properties below are
   predicates or conditional implications, not certificates for a fitted net.
   The history contains only observations available before a proposal. -/
namespace L2O

-- Shared parameter type and constant number of state channels per vertex.
structure Family (P : Type) (H D : Nat → Type) where
  slots : Nat
  update : P → (n : Nat) → H n → D n

-- Apply this predicate for transport of the entire observed history and
-- the corresponding displacement. Translation acts trivially on d.
def Equivariant {H D P : Type} (pi : P → H → D) (hT : H → H) (dT : D → D) :=
  ∀ p h, pi p (hT h) = dT (pi p h)

def AtRest {H D P : Type} (pi : P → H → D) (rest : H → Prop) (zero : D) :=
  ∀ p h, rest h → pi p h = zero

def Causal {X H D : Type} (past : X → H) (action : X → D) :=
  ∀ x y, past x = past y → action x = action y

theorem observed_only {X H D : Type} (past : X → H) (pi : H → D) :
    Causal past (fun x => pi (past x)) := by
  intro x y h
  exact congrArg pi h

-- A state includes primal, dual, graph and memory. A round consumes one
-- physical observation and writes the next state. All rounds reuse pi.
def run {X D : Type} (pi : X → D) (advance : X → D → X) : Nat → X → X
  | 0, x => x
  | k+1, x => run pi advance k (advance x (pi x))

theorem trajectory_equivariance {X D : Type} (pi : X → D)
    (advance : X → D → X) (state : X → X) (move : D → D)
    (localEq : ∀ x, pi (state x) = move (pi x))
    (physicsEq : ∀ x d, advance (state x) (move d) = state (advance x d))
    (k : Nat) (x : X) :
    run pi advance k (state x) = state (run pi advance k x) := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih => simp only [run,localEq,physicsEq,ih]

-- Distinguish EFFECTIVE algorithms on a specified set of input problems,
-- ignoring parameter changes with the same decision function on that set.
def Separates {C Z : Type} (admissible : C → Prop) (obs : C → Z) :=
  ∀ u v, admissible u → admissible v → obs u = obs v → u = v

variable {K : Type} [Field K]
-- twice the old objective on free DOFs, using the scalar contractions
-- bᵀd, dᵀAd and the post-trial SOC-FB half squared merit.
def twiceMerit (bd dad soc : K) := dad - 2*bd + 2*soc
theorem unit_law (bd dad soc m : K) :
    twiceMerit (m*bd) (m*dad) (m*soc) = m*twiceMerit bd dad soc := by
  unfold twiceMerit
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
variable {C Z : Type}

def Distinguishable (ok : C → Prop) (obs : C → Z) (sq : C → C → K)
    (outSq : Z → Z → K) (mu : K) :=
  0 < mu ∧ ∀ u v, ok u → ok v → mu*sq u v ≤ outSq (obs u) (obs v)

theorem quantitative_separates (ok : C → Prop) (obs : C → Z)
    (sq : C → C → K) (outSq : Z → Z → K) (mu : K)
    (pd : ∀ u v, u ≠ v → 0 < sq u v) (diag : ∀ z, outSq z z = 0)
    (h : Distinguishable ok obs sq outSq mu) : Separates ok obs := by
  intro u v hu hv hsame
  by_cases eq : u = v
  · exact eq
  have lo := OrderedRing.mul_pos h.1 (pd u v eq)
  have hi := h.2 u v hu hv
  rw [hsame,diag] at hi
  grind

def Optimal (ok : C → Prop) (loss : C → K) (star : C) :=
  ok star ∧ ∀ c, ok c → loss star ≤ loss c
def VariationalUnique (ok : C → Prop) (loss : C → K) (star : C) :=
  Optimal ok loss star ∧ ∀ c, Optimal ok loss c → c = star
def Growth (ok : C → Prop) (loss : C → K) (sq : C → C → K)
    (star : C) (mu : K) :=
  ok star ∧ 0 < mu ∧ ∀ c, ok c → mu*sq c star ≤ loss c - loss star

theorem growth_unique (ok : C → Prop) (loss : C → K) (sq : C → C → K)
    (star : C) (mu : K) (pd : ∀ u v, u ≠ v → 0 < sq u v)
    (h : Growth ok loss sq star mu) : VariationalUnique ok loss star := by
  have strict (c : C) (hc : ok c) (ne : c ≠ star) : loss star < loss c := by
    have h1 := OrderedRing.mul_pos h.2.1 (pd c star ne)
    have h2 := h.2.2 c hc
    grind
  refine ⟨⟨h.1,?_⟩,?_⟩
  · intro c hc
    by_cases he : c=star
    · rw [he]; grind
    have := strict c hc he
    grind
  · intro c hc
    have := hc.2 star h.1
    by_cases he : c=star
    · exact he
    have := strict c hc.1 he
    grind

-- No global SOC convexity assumption. Bound the *actual* SOC remainder
-- separately from the frozen quadratic. Here star is stationary on the
-- chosen feasible directions. Growth is lost if the SOC bound consumes m.
theorem merit_gap (bd dad soc linear cross curv change dsoc normSq m beta : K)
    (stationary : cross-linear+dsoc=0)
    (lower : m*normSq ≤ curv)
    (remainder : -beta*normSq ≤ 2*(change-dsoc)) :
    (m-beta)*normSq ≤
       twiceMerit (bd+linear) (dad+2*cross+curv) (soc+change) -
       twiceMerit bd dad soc := by
  unfold twiceMerit
  have hh : (m-beta)*normSq=m*normSq-beta*normSq := by grind
  grind

-- A causal parameter perturbation has direct effects and feedback effects.
-- Jacobian propagation over all earlier steps is represented by one list.
-- If direct = closed - feedback, a finite feedback bound transfers a
-- lower bound on direct effects to actual trajectory effects.
theorem closed_loop_bound (direct closed feedback nu gain size : K)
    (dominates : nu*size ≤ direct)
    (triangle : direct ≤ closed + feedback)
    (bounded : feedback ≤ gain*closed) :
    nu*size ≤ (1+gain)*closed := by
  have h : (1+gain)*closed = closed+gain*closed := by grind
  grind
end L2O
#print axioms L2O.trajectory_equivariance
#print axioms L2O.quantitative_separates
#print axioms L2O.growth_unique
#print axioms L2O.merit_gap
#print axioms L2O.closed_loop_bound

namespace L2O
-- An implementation receives observations, never the problem or its future.
-- Each vertex carries a fixed number of 3-vector slots regardless of n.
structure Algorithm (P K : Type) (Obs : Nat → Type) where
  slots : Nat
  act : P → (n : Nat) → Obs n → (Fin n → Fin slots → Fin 3 → K) →
    (Fin n → Fin 3 → K)
  store : P → (n : Nat) → Obs n → (Fin n → Fin slots → Fin 3 → K) →
    (Fin n → Fin 3 → K) → (Fin n → Fin slots → Fin 3 → K)

-- Scale assumptions concern physical inputs, not arbitrary changes of material.
structure Transforms (H D K : Type) (n : Nat) where
  translate : (Fin 3 → K) → H → H
  reorder : (Fin n → Fin n) → H → H
  permuteD : (Fin n → Fin n) → D → D
  units : K → K → H → H
  length : K → D → D

variable {P H D K : Type} [Field K] [LT K]
def Principles (n : Nat) (pi : P → H → D) (t : Transforms H D K n) :=
  (∀ v, Equivariant pi (t.translate v) id) ∧
  (∀ p q : Fin n → Fin n, (∀ i, q (p i) = i) → (∀ i, p (q i) = i) →
     Equivariant pi (t.reorder p) (t.permuteD p)) ∧
  (∀ l, 0 < l → Equivariant pi (t.units l 1) (t.length l)) ∧
  (∀ e, 0 < e → Equivariant pi (t.units 1 e) id)

-- One advance returns the new state and measured score for one queried action.
def trace {X : Type} (pi : X → D) (advance : X → D → X × K) :
    Nat → X → List (D × K)
  | 0, _ => []
  | k+1, x =>
    let d := pi x
    let r := advance x d
    (d,r.2)::trace pi advance k r.1

omit [Field K] [LT K] in
theorem trace_budget {X : Type} (pi : X → D) (advance : X → D → X × K)
    (k : Nat) (x : X) : (trace pi advance k x).length = k := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih => simp [trace,ih]

-- Each running total appears exactly once in prefixSum.
def prefixSum : List K → K → K
  | [], _ => 0
  | x::xs, a => (a+x) + prefixSum xs (a+x)
omit [LT K] in
theorem prefix_units (xs : List K) (a e : K) :
    prefixSum (xs.map (fun v => e*v)) (e*a) = e*prefixSum xs a := by
  induction xs generalizing a with
  | nil => simp [prefixSum]; grind
  | cons x xs ih =>
    simp only [List.map_cons,prefixSum]
    have h : e*a+e*x=e*(a+x) := by grind
    rw [h,ih]
    grind

-- Whole-trajectory response, allowing for nuisance symmetries.
def Equivalent {X : Type} (pi : P → X → D) (reachable : X → Prop) (u v : P) :=
  ∀ x, reachable x → pi u x = pi v x
def IdentifiableOn {X Z : Type} (pi : P → X → D) (reachable : X → Prop)
    (trajectory : P → Z) := ∀ u v, trajectory u = trajectory v → Equivalent pi reachable u v
end L2O
#print axioms L2O.trace_budget
#print axioms L2O.prefix_units

namespace GraphRule
open Lean.Grind
variable {K : Type} [Field K]
-- Per-component unit law for both measured forces, their difference,
-- and any stored force. Here L scales lengths and M scales energies.
theorem force_channel (b k L M li mi : K) (hk : k ≠ 0)
    (hl : L*li=1) (hm : M*mi=1) (hnew : M*li^2*k ≠ 0) :
    (M*li*b)/(M*li^2*k) = L*(b/k) := by
  have h1 := Field.mul_inv_cancel hk
  have h2 := Field.mul_inv_cancel hnew
  have h3 : (M*li^2*k)*(L*(b/k)) = (L*li)*(k*k⁻¹)*(M*li*b) := by grind
  have h4 : (M*li*b)/(M*li^2*k) = ((M*li^2*k)*(L*(b/k)))*(M*li^2*k)⁻¹ := by grind
  have h5 : ((M*li^2*k)*(L*(b/k)))*(M*li^2*k)⁻¹ =
      ((M*li^2*k)*(M*li^2*k)⁻¹)*(L*(b/k)) := by grind
  rw [h4,h5,h2]
  grind

-- Zero-safe ratios include the all-zero vector state.
variable [DecidableEq K]
def ratio (x ref : K) := if ref=0 then 0 else x/ref
theorem common_ratio (x r L : K) (hl : L ≠ 0) :
    ratio (L*x) (L*r)=ratio x r := by
  unfold ratio
  by_cases hx : r=0
  · subst r; simp; grind
  have hn : L*r ≠ 0 := by grind
  rw [if_neg hn, if_neg hx]
  have h := Field.mul_inv_cancel hx
  have h2 := Field.mul_inv_cancel hn
  have e : (L*r)*(x/r)=(r*r⁻¹)*(L*x) := by grind
  have e2 : (L*x)/(L*r) = ((L*r)*(x/r))*(L*r)⁻¹ := by grind
  have e3 : ((L*r)*(x/r))*(L*r)⁻¹ = ((L*r)*(L*r)⁻¹)*(x/r) := by grind
  rw [e2,e3,h2]
  grind

omit [DecidableEq K] in
def mix (xs : List (K × K)) := xs.foldr (fun p s => p.1*p.2+s) 0
omit [DecidableEq K] in
theorem vector_readout (xs : List (K × K)) (L : K) :
    mix (xs.map (fun p => (p.1,L*p.2))) = L*mix xs := by
  induction xs with
  | nil => simp [mix]; grind
  | cons x xs ih =>
    change x.1*(L*x.2)+mix (xs.map (fun p => (p.1,L*p.2)))=L*(x.1*x.2+mix xs)
    rw [ih]
    grind
end GraphRule
#print axioms GraphRule.force_channel
#print axioms GraphRule.common_ratio
#print axioms GraphRule.vector_readout

namespace L2O
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
    [Std.IsLinearOrder K] [OrderedRing K]
variable {C X Z : Type}

-- A sufficient condition for growth of the *full* measured score. mid and
-- feasible have to make sense on the induced set of decisions. This is not
-- obtained merely by having a positive quadratic in one isolated round.
theorem midpoint_growth (ok : C → Prop) (loss : C → K)
    (sq : C → C → K) (mid : C → C → C) (star : C) (mu : K)
    (ho : Optimal ok loss star) (hp : 0 < mu)
    (hc : ∀ c, ok c → ok (mid c star))
    (bend : ∀ c, ok c → 2*loss (mid c star)+mu*sq c star ≤ loss c+loss star) :
    Growth ok loss sq star mu := by
  refine ⟨ho.1,hp,?_⟩
  intro c h
  have h1 := ho.2 (mid c star) (hc c h)
  have h2 := bend c h
  grind

-- Triangular feedback. Direct changes at the visited states drive future
-- observations through earlier actions. Exact zeros agree over the entire
-- recorded prefix, even when amplification is large. The converse needs
-- every intermediate action, not only an endpoint.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem feedback_kernel (n : Nat) (direct response fb : Nat → K)
    (causalZero : ∀ k, (∀ j, j<k → response j = 0) → fb k=0)
    (evolution : ∀ k, response k = direct k + fb k) :
    (∀ k, k<n → response k=0) ↔ (∀ k, k<n → direct k=0) := by
  constructor
  · intro h k hk
    have hf := causalZero k (fun j hj => h j (by omega))
    have he := evolution k
    have hr := h k hk
    grind
  · intro h k hk
    induction k using Nat.strongRecOn with
    | ind k ih =>
      have hf := causalZero k (fun j hj => ih j hj (by omega))
      rw [evolution, h k hk, hf]
      grind

-- A recorded state can fail to distinguish different parameters. A family
-- is identifiable on the declared domain only if *all* its test cases
-- together separate distinct decisions.
def TestedOn (suite : X → Prop) (predict : C → X → Z) (u v : C) :=
    ∀ x, suite x → predict u x = predict v x

def MateriallyAdaptive (pi : C → X → Z) (p : C) (sameNow : X → X → Prop)
    (reachable : X → Prop) :=
  ∃ x y, reachable x ∧ reachable y ∧ sameNow x y ∧ pi p x ≠ pi p y

-- The same set of inputs is compared at each origin. A positive change of
-- energy unit for that origin preserves the ordering even when raw Q<0.
theorem paired_order (u v factor : K) (pos : 0 < factor) :
    u < v ↔ factor*u < factor*v := by
  constructor
  · intro h
    have lt := OrderedRing.mul_pos pos (show 0 < v-u by grind)
    have h1 : factor*(v-u)=factor*v-factor*u := by grind
    grind
  · intro h
    by_cases h1 : u < v
    · exact h1
    have hn := OrderedRing.mul_nonneg (show 0 ≤ factor by grind) (show 0 ≤ u-v by grind)
    have hh : factor*(u-v)=factor*u-factor*v := by grind
    grind
end L2O
#print axioms L2O.midpoint_growth
#print axioms L2O.feedback_kernel
#print axioms L2O.paired_order
