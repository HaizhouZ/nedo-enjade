import Containment
import Ring
open Lean.Grind RingWitness

namespace Load
variable {K : Type} [Field K] [LE K] [LT K] [Std.LawfulOrderLT K]
    [Std.IsLinearOrder K] [OrderedRing K]

-- a and 2a are a single added coordinate of two inputs with identical
-- observed history and stiffness. Keep all graph residuals at identity.
-- Set the encoder to [t,-t,1,-1,0,...] using RingWitness.encode.
-- With a constant controller, the first output coordinate distinguishes
-- these inputs. The new features are sufficient, even without a second hop.
theorem separates (g : Activations K) (r : Root K) (eps scale a : K)
    (he : 0 ≤ eps) (hs : 0 < scale) (ha : 0 < a) :
    let act := fun v => readout g (projected r.root eps) scale (encode g a (2*a) v)
    act a < act (2*a) := by
  have h := encode_pair g a (2*a) (by grind) (by grind)
  have pos := phi_pos r eps he 1 (by grind)
  have act : 0 < silu g (phi r.root eps 1) :=
    OrderedRing.mul_pos pos (g.sig_pos _)
  have z : silu g 0 = 0 := Semiring.zero_mul _
  dsimp only
  rw [h.1,h.2]
  unfold readout
  rw [show projected r.root eps = phi r.root eps from funext (projected_eq r.root eps)]
  rw [phi_zero,z,g.tanh_zero,Semiring.mul_zero]
  exact OrderedRing.mul_pos hs (g.tanh_pos _ act)

-- A class containing every baseline policy inherits at least one blind
-- nonzero function if the baseline admits one, regardless of parameterization.
omit [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem conflict {A B X : Type} (base : A → X → K) (model : B → X → K)
    (inclusion : ∀ p, ∃ q, ∀ x, model q x = base p x)
    (p : A) (x xx : X) (blind : base p xx = base p x) (ne : base p x ≠ 0) :
    ¬ (∀ q, model q xx = 2 * model q x) := by
  obtain ⟨q,h⟩ := inclusion p
  intro all
  have same := all q
  rw [h,h] at same
  exact ne (Capacity.incompatible _ _ blind same)
end Load
#print axioms Load.separates
#print axioms Load.conflict
