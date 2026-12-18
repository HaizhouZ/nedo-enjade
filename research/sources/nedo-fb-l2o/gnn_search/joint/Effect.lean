import Amplitude
open Lean.Grind Frobenius Observable
namespace Effect
variable {K : Type} [Field K]

-- The same fixed nonzero observation fails to distinguish two *active*
-- channels, even if every vertex is observed. On another triangle the
-- two policies disagree. This is not a global weight redundancy.
theorem nonzero_tie (p a b u v t : K) (ht : t ≠ 0) (x h s : Vec K) :
    node x x h s (p+t) (a-t) b u v = node x x h s p a b u v ∧
    node (fun _ => 0) e1 h s (p+t) (a-t) b u v 0 ≠
      node (fun _ => 0) e1 h s p a b u v 0 := by
  constructor
  · funext i; unfold node; grind
  · unfold node; simp [e1]; all_goals grind

-- Every visited input contributes a linear map on the same raw parameters.
-- When the input is frozen the loss cannot distinguish equal displacements.
omit [Field K] in
theorem identical {P D : Type} (readout : P → D) (score : D → K)
    (p q : P) (same : readout p = readout q) :
    score (readout p) = score (readout q) := congrArg score same

-- An action-only observation cannot certify that the physical feedback
-- distinguishes the same perturbation (compare the full and zero channels).
theorem blind_feedback (s : K) (hs : s ≠ 0) :
    (1:K)*s ≠ 0 ∧ (0:K)*s = 0 := by grind

-- On a smooth branch, C=||R||²/2. Along a single parameter direction,
-- d(t)=d+t*v and R(t)=r+t*w+t²*z/2 to second order. Write contractions
-- vv=vᵀAv, ww=wᵀw, rz=rᵀz. The last term matters away from R=0.
theorem soc_second (r w z t : K) :
    (2*r+2*t*w+t^2*z)^2 =
      4*r^2+8*t*r*w+4*t^2*(w^2+r*z)+4*t^3*w*z+t^4*z^2 := by grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
-- The loss has a quadratic piece and an actual contact piece. Even a
-- full-rank SOC differential is unnecessary when the quadratic part can
-- see that direction. Neither bound is inferred from parameter count.
theorem second_lower (vv ww rz U D m beta eta : K)
    (bulk : m*U ≤ vv) (feedback : 0 ≤ ww) (change : -beta*U ≤ rz)
    (design : eta*D ≤ U) (gap : beta < m) :
    (m-beta)*eta*D ≤ vv + ww + rz := by
  have := OrderedRing.mul_nonneg (show 0 ≤ m-beta by grind)
    (show 0 ≤ U-eta*D by grind)
  grind

-- Same observable input, orthogonal subspace curvature k and positive step t.
-- Along that mode the sign is exact, not decided by the dimension metric.
theorem threshold (k t : K) (positive : 0 < t) :
    k*t^2-2*t < 0 ↔ k*t < 2 := by
  constructor
  · intro h
    by_cases yes : k*t < 2
    · exact yes
    · have := OrderedRing.mul_nonneg (show 0 ≤ k*t-2 by grind)
        (show 0 ≤ t by grind)
      grind
  · intro h
    have := OrderedRing.mul_pos (show 0 < 2-k*t by grind) positive
    grind
end Effect
#print axioms Effect.nonzero_tie
#print axioms Effect.identical
#print axioms Effect.blind_feedback
#print axioms Effect.soc_second
#print axioms Effect.second_lower
#print axioms Effect.threshold
