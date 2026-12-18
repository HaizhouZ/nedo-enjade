import Std

/-! A symbolic separation on the homogeneous cycle C₆.
The distinguished readout vertex is 0. The only marked vertex moves from
2 to 3. Inputs may include any common material metadata and cold history.
Neither parameters nor network evaluations are used as evidence. -/

open Lean.Grind

namespace RingWitness

abbrev Vertex := Fin 6
abbrev Signal (A : Type) := Vertex → A

def left (i : Vertex) : Vertex := ⟨(i.val + 5) % 6, by omega⟩
def right (i : Vertex) : Vertex := ⟨(i.val + 1) % 6, by omega⟩
def shift {A : Type} (x : Signal A) : Signal A := fun i => x (left i)
def mark {A : Type} (base special : A) (s : Vertex) : Signal A :=
  fun i => if i = s then special else base

def entries {A : Type} (x : Signal A) := [x 0, x 1, x 2, x 3, x 4, x 5]

-- This includes mean or RMS pooling, pooling several statistics at once,
-- and any function of the multiset. It excludes absolute vertex labels.
def Symmetric {A B : Type} (pool : Signal A → B) :=
  ∀ x y, (entries x).Perm (entries y) → pool x = pool y

def layer {A B : Type} (rule : A → A → A → B) (x : Signal A) : Signal B :=
  fun i => rule (x i) (x (left i)) (x (right i))

theorem shift_perm {A : Type} (x : Signal A) : (entries x).Perm (entries (shift x)) := by
  exact List.perm_append_singleton (l := [x 0, x 1, x 2, x 3, x 4]) (a := x 5)

theorem moving_mark {A : Type} (a b : A) : mark a b 3 = shift (mark a b 2) := by
  have index : ∀ i : Vertex, left i = 2 ↔ i = 3 := by decide
  funext i
  simp only [shift, mark, index]

theorem layer_shift {A B : Type} (rule : A → A → A → B) (x : Signal A) :
    layer rule (shift x) = shift (layer rule x) := by
  have lr : ∀ i, left (right i) = right (left i) := by decide
  funext i
  simp only [layer, shift, lr]

theorem center_local {A B : Type} (rule : A → A → A → B) (a b : A) :
    layer rule (mark a b 2) 0 = layer rule (mark a b 3) 0 := by
  rfl

-- One arbitrary shared update sees its own feature, both neighbors
-- (even in order), and symmetric input statistics. The readout at 0
-- may combine its hidden feature with any symmetric global pooling.
def oneHop {A U B R Y : Type} (pre : Signal A → U)
    (rule : U → A → A → A → B) (pool : Signal B → R)
    (head : U → B → R → Y) (x : Signal A) :=
  let u := pre x
  let h := layer (rule u) x
  head u (h 0) (pool h)

theorem one_hop_equal {A U B R Y : Type} (pre : Signal A → U)
    (rule : U → A → A → A → B) (pool : Signal B → R)
    (head : U → B → R → Y) (pre_sym : Symmetric pre) (pool_sym : Symmetric pool)
    (a b : A) :
    oneHop pre rule pool head (mark a b 2) = oneHop pre rule pool head (mark a b 3) := by
  have input : pre (mark a b 2) = pre (mark a b 3) := by
    rw [moving_mark]
    exact pre_sym _ _ (shift_perm _)
  let rule' := rule (pre (mark a b 3))
  have output : pool (layer rule' (mark a b 2)) = pool (layer rule' (mark a b 3)) := by
    rw [moving_mark, layer_shift]
    exact pool_sym _ _ (shift_perm _)
  unfold oneHop
  rw [input]
  change head _ (layer rule' (mark a b 2) 0) (pool (layer rule' (mark a b 2))) =
    head _ (layer rule' (mark a b 3) 0) (pool (layer rule' (mark a b 3)))
  rw [center_local, output]

variable {K : Type} [Field K]

def total (xs : List K) := xs.foldr (fun a b => a + b) 0

-- The official global mean and the shared squared-magnitude statistic
-- are examples. Postcomposition can divide by the count and take a root.
theorem statistic_symmetric {A U : Type} (f : A → K) (post : K → U) :
    Symmetric (fun x => post (total ((entries x).map f))) := by
  intro x y h
  apply congrArg post
  exact (h.map f).foldr_eq' (f := fun a b => a + b) (by intros; grind) 0

def step (φ : K → K) := layer (fun t l r => t + (φ l + φ r) / 2)
def twoHop (φ : K → K) (x : Signal K) := step φ (step φ x) 0

-- At 0 only the neighbor 1 can have received the signal from vertex 2.
-- Neither neighbor can have received the signal from vertex 3.
theorem two_values (φ : K → K) (zero : φ 0 = 0) :
    twoHop φ (mark 0 1 2) = φ (φ 1 / 2) / 2 ∧
    twoHop φ (mark 0 1 3) = 0 := by
  have vanish : (0:K) / 2 = 0 := by rw [Field.div_eq_mul_inv, Semiring.zero_mul]
  have add_zero (z : K) : 0 + z = z := by grind
  constructor
  · change 0 + (φ 0 + φ 0)/2 +
      (φ (0 + (φ 0 + φ 0)/2) + φ (0 + (φ 0 + φ 1)/2))/2 = _
    simp only [zero, add_zero, vanish]
  · change 0 + (φ 0 + φ 0)/2 +
      (φ (0 + (φ 0 + φ 0)/2) + φ (0 + (φ 0 + φ 0)/2))/2 = _
    simp only [zero, add_zero, vanish]

section Order
variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

private theorem divide_pos {a b : K} (ha : 0 < a) (hb : 0 < b) : 0 < a / b := by
  have ne : b ≠ 0 := by grind
  have inv := Field.mul_inv_cancel ne
  have ip : 0 < b⁻¹ := by
    by_cases ok : 0 < b⁻¹
    · exact ok
    have bad := OrderedRing.mul_nonneg (show 0 ≤ b by grind) (show 0 ≤ -b⁻¹ by grind)
    grind
  rw [Field.div_eq_mul_inv]
  exact OrderedRing.mul_pos ha ip

theorem two_hop_separates (φ : K → K) (zero : φ 0 = 0)
    (positive : ∀ t, 0 < t → 0 < φ t) :
    twoHop φ (mark 0 1 3) < twoHop φ (mark 0 1 2) := by
  obtain ⟨near, far⟩ := two_values φ zero
  rw [near, far]
  have p : (0:K) < 2 := by grind
  exact divide_pos (positive _ (divide_pos (positive 1 (by grind)) p)) p
end Order

-- A width-96 state c+t u has coordinates [t,-t,1,-1,0,...,0].
-- Both c and u have zero mean and squared length two. The affine
-- LayerNorm parameters are γ=1 and β=0. The variance uses divisor 96.
def hidden (t : K) := [t, -t, 1, -1] ++ List.replicate 92 0

def mean96 (t : K) := total (hidden t) / 96
def var96 (t : K) := total ((hidden t).map (fun v => (v - mean96 t)^2)) / 96

theorem width96 (t : K) : (hidden t).length = 96 := by simp [hidden]

private theorem zeros (n : Nat) : total (List.replicate n (0:K)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ]
    change (0:K) + total (List.replicate n 0) = 0
    rw [ih]
    grind

theorem mean_zero (t : K) : mean96 t = 0 := by
  change (t + (-t + (1 + (-1 + total (List.replicate 92 (0:K)))))) / 96 = 0
  rw [zeros, Field.div_eq_mul_inv]
  grind

theorem variance (t : K) : var96 t = (2 + 2*t^2) / 96 := by
  have scalar (z : K) : (z - mean96 t)^2 = z^2 := by rw [mean_zero]; grind
  unfold var96 hidden
  simp only [List.map_append, List.map_cons, List.map_nil, List.map_replicate, scalar]
  have zz : (0:K)^2 = 0 := by grind
  rw [zz]
  change (t^2 + ((-t)^2 + (1^2 + ((-1)^2 + total (List.replicate 92 (0:K)))))) / 96 = _
  rw [zeros, Field.div_eq_mul_inv, Field.div_eq_mul_inv]
  grind

def phi (root : K → K) (eps t : K) := t / root ((2+2*t^2)/96 + eps)

-- Projection uuᵀ/2 on the mean of normalized states reads their average
-- first-minus-second coordinate divided by two, and writes along u.
def projected (root : K → K) (eps t : K) :=
  let d := root (var96 t + eps)
  ((t - mean96 t)/d - (-t - mean96 t)/d) / 2

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem projected_eq (root : K → K) (eps t : K) :
    projected root eps t = phi root eps t := by
  unfold projected phi
  rw [variance, mean_zero]
  have := Field.mul_inv_cancel (show (2:K) ≠ 0 by grind)
  simp only [Field.div_eq_mul_inv]
  grind

structure Root (K : Type) [Field K] [LE K] where
  root : K → K
  square : ∀ a, 0 ≤ a → (root a)^2 = a
  nonnegative : ∀ a, 0 ≤ a → 0 ≤ root a

omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem phi_zero (root : K → K) (eps : K) : phi root eps 0 = 0 := by
  unfold phi
  rw [Field.div_eq_mul_inv, Semiring.zero_mul]

theorem phi_pos (r : Root K) (eps : K) (he : 0 ≤ eps) :
    ∀ t, 0 < t → 0 < phi r.root eps t := by
  intro t ht
  let d := (2 + 2*t^2)/96 + eps
  have sq : 0 ≤ t^2 := OrderedRing.sq_nonneg
  have v := divide_pos (show 0 < 2 + 2*t^2 by grind) (show (0:K) < 96 by grind)
  have hd : 0 < d := by unfold d; grind
  have h0 : 0 ≤ d := by grind
  have h1 := r.square d h0
  have h2 := r.nonnegative d h0
  have hn : r.root d ≠ 0 := by
    intro neq
    rw [neq] at h1
    grind
  have h3 : 0 < r.root d := by grind
  exact divide_pos ht h3

theorem projected_separation (r : Root K) (eps : K) (he : 0 ≤ eps) :
    twoHop (projected r.root eps) (mark 0 1 3) <
      twoHop (projected r.root eps) (mark 0 1 2) := by
  rw [show projected r.root eps = phi r.root eps from funext (projected_eq r.root eps)]
  exact two_hop_separates _ (phi_zero _ _) (phi_pos r eps he)

-- A two-stage shared update admits an exact identity second stage.
-- In a residual MeanGraphBlock this is achieved with zero projection
-- and zero final MLP affine map, independent of the GELU computation.
def twoLayers {A U B R Y : Type} (pre : Signal A → U)
    (first : U → A → A → A → B) (second : B → B → B → B) (pool : Signal B → R)
    (head : U → B → R → Y) (x : Signal A) :=
  let u := pre x
  let h := layer second (layer (first u) x)
  head u (h 0) (pool h)

theorem embedding {A U B R Y : Type} (pre : Signal A → U)
    (rule : U → A → A → A → B) (pool : Signal B → R)
    (head : U → B → R → Y) :
    twoLayers pre rule (fun here _ _ => here) pool head = oneHop pre rule pool head :=
  rfl

-- Only the stated scalar activation properties are used. a and b are
-- the two distinct nonnegative first coordinates AFTER normalization
-- and soft clipping. A constant positive step scale is sufficient.
structure Activations (K : Type) [Field K] [LE K] [LT K] where
  sigmoid : K → K
  sig_pos : ∀ x, 0 < sigmoid x
  sig_mono : ∀ x y, x < y → sigmoid x ≤ sigmoid y
  tanh : K → K
  tanh_zero : tanh 0 = 0
  tanh_pos : ∀ x, 0 < x → 0 < tanh x

def silu (g : Activations K) (v : K) := v * g.sigmoid v

def encode (g : Activations K) (a b v : K) :=
  (silu g v - silu g a) / (silu g b - silu g a)

theorem encode_pair (g : Activations K) (a b : K) (ha : 0 ≤ a) (hb : a < b) :
    encode g a b a = 0 ∧ encode g a b b = 1 := by
  have gap : 0 < silu g b - silu g a := by
    have hv := OrderedRing.mul_pos (show 0 < b-a by grind) (g.sig_pos b)
    have hw := OrderedRing.mul_nonneg ha (show 0 ≤ g.sigmoid b - g.sigmoid a by
      have := g.sig_mono a b hb
      grind)
    unfold silu
    grind
  constructor
  · unfold encode
    rw [Field.div_eq_mul_inv]
    grind
  · unfold encode
    rw [Field.div_eq_mul_inv]
    exact Field.mul_inv_cancel (by grind)

theorem encode_mark (g : Activations K) (a b : K) (ha : 0 ≤ a) (hb : a < b)
    (s : Vertex) :
    (fun i => encode g a b (mark a b s i)) = mark 0 1 s := by
  obtain ⟨base, special⟩ := encode_pair g a b ha hb
  funext i
  unfold mark
  split <;> assumption

def readout (g : Activations K) (φ : K → K) (scale t : K) :=
  scale * g.tanh (silu g (φ t))

def witness (g : Activations K) (φ : K → K) (scale a b : K) (x : Signal K) :=
  readout g φ scale (twoHop φ (fun i => encode g a b (x i)))

-- Realization uses local operations only and so may ignore the pool.
omit [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem realization (g : Activations K) (φ : K → K) (scale a b : K) :
    witness g φ scale a b =
      twoLayers (fun _ => ())
        (fun _ t l r => encode g a b t +
          (φ (encode g a b l) + φ (encode g a b r))/2)
        (fun t l r => t + (φ l + φ r)/2)
        (fun _ => ()) (fun _ t _ => readout g φ scale t) := rfl

theorem readout_separation (g : Activations K) (r : Root K) (eps scale a b : K)
    (he : 0 ≤ eps) (hs : 0 < scale) (ha : 0 ≤ a) (hb : a < b) :
    witness g (projected r.root eps) scale a b (mark a b 3) <
      witness g (projected r.root eps) scale a b (mark a b 2) := by
  have φpos := phi_pos r eps he
  have φzero := phi_zero r.root eps
  obtain ⟨_, far⟩ := two_values _ φzero
  have p := two_hop_separates _ φzero φpos
  rw [far] at p
  have positive := φpos _ p
  have act : 0 < silu g (phi r.root eps (twoHop (phi r.root eps) (mark 0 1 2))) :=
    OrderedRing.mul_pos positive (g.sig_pos _)
  have z : silu g 0 = 0 := Semiring.zero_mul _
  unfold witness readout
  rw [show projected r.root eps = phi r.root eps from funext (projected_eq r.root eps)]
  rw [encode_mark g a b ha hb, encode_mark g a b ha hb, far, φzero, z, g.tanh_zero,
    Semiring.mul_zero]
  exact OrderedRing.mul_pos hs (g.tanh_pos _ act)

theorem beyond_one_hop {U B R : Type} (pre : Signal K → U)
    (rule : U → K → K → K → B) (pool : Signal B → R)
    (head : U → B → R → K) (pre_sym : Symmetric pre) (pool_sym : Symmetric pool)
    (g : Activations K) (r : Root K) (eps scale a b : K)
    (he : 0 ≤ eps) (hs : 0 < scale) (ha : 0 ≤ a) (hb : a < b) :
    oneHop pre rule pool head ≠ witness g (projected r.root eps) scale a b := by
  intro eq
  have same := one_hop_equal pre rule pool head pre_sym pool_sym a b
  rw [eq] at same
  have sep := readout_separation g r eps scale a b he hs ha hb
  rw [same] at sep
  grind
end RingWitness

#print axioms RingWitness.one_hop_equal
#print axioms RingWitness.two_hop_separates
#print axioms RingWitness.projected_separation
#print axioms RingWitness.embedding
#print axioms RingWitness.realization
#print axioms RingWitness.readout_separation
#print axioms RingWitness.beyond_one_hop
