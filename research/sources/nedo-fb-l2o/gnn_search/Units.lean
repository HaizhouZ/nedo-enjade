import Laws
open Lean.Grind Paths Certified GraphBound
namespace Units
variable {K : Type} [Field K] {n m : Nat}

-- l scales lengths. e² scales energy. t=e/l scales sqrt(stiffness).
-- Current and previous forces transform by e*t. q transforms by t².
theorem cancel (x k t : K) (ht : t ≠ 0) (hk : k ≠ 0) :
    (t*x)/(t*k) = x/k := by
  have he := Field.mul_inv_cancel hk
  have hi := Field.mul_inv_cancel (show t*k ≠ 0 by grind)
  simp only [Field.div_eq_mul_inv]
  have eq : (t*x)*(t*k)⁻¹=((t*k)*(t*k)⁻¹)*(x*k⁻¹) := by grind
  rw [eq,hi];grind

theorem encode (b s e l k t : K) (ht : t ≠ 0) (hk : k ≠ 0) (unit : t*l=e) :
    (e*t*b)/(t*k) = e*(b/k) ∧ (t*k)*(l*s) = e*(k*s) := by
  have h := cancel (e*b) k t ht hk
  rw [show e*t*b=t*(e*b) by grind,h]
  grind

theorem decode (y e l k t : K) (ht : t ≠ 0) (hk : k ≠ 0) (unit : t*l=e) :
    (e*y)/(t*k) = l*(y/k) := by
  rw [show e*y=t*(l*y) by grind,cancel (l*y) k t ht hk]
  grind

-- q root is per stiffness component, R is the sum of the three roots.
theorem context (q R t : K) (ht : t ≠ 0) (hR : R ≠ 0) :
    (t*q)/(t*R) = q/R := cancel q R t ht hR

variable [LE K] [LT K] [DecidableLT K]
def amove (G : Graph n K) (f : Signal n m K)
    (a : Fin m → K) (B : Matrix m K) (c : Fin m → K)
    (r : Fin n → K) (b past move : Signal n 3 K) :=
  let force := fun g : Signal n 3 K => fun i j => g i j/r i
  let step := fun i j => r i*move i j
  fun i j => local2 G f a B c activation (force b) step (force past) i j / r i

-- The policy does not query position, only past observations and the
-- conditioned graph. A rigid translation leaves these inputs unchanged.
theorem transfer (G : Graph n K) (f : Signal n m K)
    (a : Fin m → K) (B : Matrix m K) (c : Fin m → K)
    (r : Fin n → K) (b past move : Signal n 3 K)
    (l e t : K) (ht : t ≠ 0) (he : e ≠ 0) (hr : ∀ i, r i ≠ 0) (unit : t*l=e) :
    amove G f a B c (fun i => t*r i) (Laws.sc (e*t) b) (Laws.sc (e*t) past) (Laws.sc l move) =
    Laws.sc l (amove G f a B c r b past move) := by
  have hf (v : Signal n 3 K) :
    (fun i j => Laws.sc (e*t) v i j / (t*r i)) =
      Laws.sc e (fun i j => v i j / r i) := by
    funext i j; exact (encode (v i j) 0 _ _ _ _ ht (hr i) unit).1
  have hs : (fun i j => t*r i * Laws.sc l move i j) =
    Laws.sc e (fun i j => r i*move i j) := by
    funext i j;exact (encode 0 (move i j) _ _ _ _ ht (hr i) unit).2
  unfold amove
  dsimp only
  rw [hf,hs,hf,Laws.scaled _ _ _ _ _ _ _ _ _ he]
  funext i j
  exact decode _ _ _ _ _ ht (hr i) unit
end Units
#print axioms Units.transfer
