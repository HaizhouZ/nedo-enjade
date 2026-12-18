import Unique
open Lean.Grind Frobenius
namespace Signal
set_option maxHeartbeats 1900000
variable {K : Type} [Field K]
def numerator (S F R J a g b c e : K) := S*(a+g)+F*b+R*c+J*e
def pair (x y u v : K) := u*(x+y)+v*(x-y)

-- No factorization of trainable tensors. The coefficients of the
-- differential are independent of the point in parameter space.
theorem exact_step (S F R J a g b c e A G B C E t : K) :
    numerator S F R J (a+t*A) (g+t*G) (b+t*B) (c+t*C) (e+t*E) -
    numerator S F R J a g b c e = t*numerator S F R J A G B C E := by
  unfold numerator
  grind

theorem radial (S F R J a g b c e d : K) :
    numerator S F R J (a+d) g (b+d) (c+d) e -
    numerator S F R J a g b c e = d*(S+F+R) := by
  unfold numerator; grind

theorem radial_edge (x y u v d : K) :
    pair x y (u+d) (v+d)-pair x y u v=2*d*x := by unfold pair;grind

theorem physical_pair (x y u v : K) :
    x*pair x y u v+y*pair y x u v=u*(x+y)^2+v*(x-y)^2 := by
  unfold pair;grind

-- The counterexample to normalizing over neighbors at each receiver.
-- Each received message is pair/2. Four leaves all have coefficient 1.
theorem star (e : K) :
    (-2)*pair (-2) 1 1 e + 4*pair 1 (-2) 1 e = 2*(-1+9*e) := by
  unfold pair;grind

def proj (x z : Vec K) (i : Fin 3) := (sq x*z i-dot x z*x i)/(sq x+sq z)
theorem perp (x z : Vec K) : dot x (proj x z)=0 := by
  simp only [dot,proj,sq,Field.div_eq_mul_inv];grind

theorem proj_scaled (x z : Vec K) (k : K) (hk : k≠0) :
    proj (fun i => k*x i) (fun i => k*z i) = fun i => k*proj x z i := by
  have r : sq (fun i => k*x i) = k^2*sq x := by unfold sq dot;grind
  have s : sq (fun i => k*z i) = k^2*sq z := by unfold sq dot;grind
  have p : dot (fun i => k*x i) (fun i => k*z i) = k^2*dot x z := by unfold dot;grind
  funext i
  unfold proj
  rw [r,s,p]
  by_cases hd : sq x + sq z = 0
  · rw [show k^2*sq x+k^2*sq z=0 by grind,hd]
    simp [Field.div_eq_mul_inv]
    all_goals grind
  have ha := Field.mul_inv_cancel hd
  have hb := Field.mul_inv_cancel (show k^2*sq x+k^2*sq z≠0 by grind)
  simp only [Field.div_eq_mul_inv]
  grind

-- Input x and h are orthogonal so their two transverse coefficients
-- can be read without reference to any spatial or material terms.
theorem history (r t : K) :
    proj Observable.e1 (Observable.e2 r) = Observable.e2 (Observable.gain r) ∧
    proj Observable.e1 (Observable.e3 t) = Observable.e3 (Observable.gain t) := by
  constructor <;> funext i <;> have h : i=0 ∨ i=1 ∨ i=2 := by omega
  all_goals
    rcases h with rfl|rfl|rfl <;>
      simp [proj,sq,dot,Observable.e1,Observable.e2,Observable.e3,Observable.gain] <;> grind

-- Contrast with compensating parameters ab. c and h are reciprocal.
theorem factor (a b c h u : K) (hc : c*h=1) :
    (c*a)*(h*b)=a*b ∧ (c*a)*u=c*(a*u) := by grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
theorem positive (S F R J a g b c e : K)
    (hs : 0 < S) (hf : 0 ≤ F) (_hr : 0 ≤ R)
    (hj : -R ≤ J ∧ J ≤ R) (ha : 0 < a+g) (hb : 0 ≤ b) (he : -c ≤ e ∧ e ≤ c) :
    0 < numerator S F R J a g b c e := by
  have := OrderedRing.mul_pos hs ha
  have := OrderedRing.mul_nonneg hf hb
  have := OrderedRing.mul_nonneg (show 0 ≤ R+J by grind) (show 0 ≤ c+e by grind)
  have := OrderedRing.mul_nonneg (show 0 ≤ R-J by grind) (show 0 ≤ c-e by grind)
  unfold numerator
  grind

-- J=sum <x,s>/max(S,R). Dot inequality across both endpoints.
theorem signed_ratio (S R D J Q : K) (hS : 0 ≤ S) (hR : 0 ≤ R)
    (h : -S*R ≤ D ∧ D ≤ S*R) (m : S ≤ Q ∧ R ≤ Q)
    (eq : J*Q=D) (zero : Q=0 → J=0) : -R ≤ J ∧ J ≤ R := by
  have := OrderedRing.mul_nonneg (show 0 ≤ Q-S by grind) hR
  by_cases pos : 0 < Q
  · constructor
    · by_cases a : -R ≤ J
      · exact a
      have := OrderedRing.mul_pos (show 0 < -J-R by grind) pos;grind
    · by_cases a : J ≤ R
      · exact a
      have := OrderedRing.mul_pos (show 0 < J-R by grind) pos;grind
  · have q0 : Q=0 := by
      have lq : 0 ≤ Q := by grind
      have uq : Q ≤ 0 := by grind
      exact Std.le_antisymm uq lq
    rw [zero q0]; grind

-- Weight perturbations bounded by eta: use |J|<=R.
theorem edge_bound (S F R J a g b c e eta : K) (hs : 0 ≤ S) (hf : 0 ≤ F)
    (hr : 0 ≤ R) (hj : -R ≤ J ∧ J ≤ R) (pos : 0 ≤ eta)
    (ha : Spline.Box eta a) (hg : Spline.Box eta g) (hb : Spline.Box eta b)
    (hc : Spline.Box eta c) (he : Spline.Box eta e) :
    Spline.Box (2*eta*(S+F+R)) (numerator S F R J a g b c e) := by
  have h (t v : K) (ht : 0 ≤ t) (hv : Spline.Box eta v) :
      -t*eta ≤ t*v ∧ t*v ≤ t*eta := by
    have := OrderedRing.mul_nonneg ht (show 0 ≤ eta-v by unfold Spline.Box at *;grind)
    have := OrderedRing.mul_nonneg ht (show 0 ≤ eta+v by unfold Spline.Box at *;grind)
    grind
  have := h S a hs ha
  have := h S g hs hg
  have := h F b hf hb
  have := h R c hr hc
  have := h (R+J) e (by grind) he
  have := h (R-J) e (by grind) he
  have := OrderedRing.mul_nonneg hf pos
  unfold Spline.Box numerator
  grind

-- Edge message is pair/2 and W is symmetric stochastic. This inequality
-- adds across components and edges. The two transverse channels add eta.
theorem edge_squared (x y a b eta : K) (ha : a^2 ≤ 4*eta^2) (hb : b^2 ≤ 4*eta^2) :
    (pair x y a b)^2 + (pair y x a b)^2 ≤ 16*eta^2*(x^2+y^2) := by
  have := OrderedRing.mul_nonneg (show 0 ≤ 4*eta^2-a^2 by grind) (Geometry.nn (x+y))
  have := OrderedRing.mul_nonneg (show 0 ≤ 4*eta^2-b^2 by grind) (Geometry.nn (x-y))
  unfold pair;grind

theorem side_bound (x z : Vec K) : 4*sq (proj x z) ≤ sq x := by
  let D := sq x + sq z
  have hx := sq_nonneg x
  have hz := sq_nonneg z
  by_cases zero : D=0
  · unfold D at zero
    have e : x=fun _ => 0 := funext (sq_eq_zero x (by grind))
    rw [e]
    simp [sq,dot,proj,Field.div_eq_mul_inv]
    all_goals grind
  have hD := Field.mul_inv_cancel zero
  have v (i : Fin 3) : D*proj x z i = sq x*z i-dot x z*x i := by
    unfold proj
    rw [Field.div_eq_mul_inv]
    change D*((_*_-_*_)*D⁻¹)=_
    grind
  have hv : D^2*sq (proj x z)=sq x*(sq x*sq z-(dot x z)^2) := by
    calc
      _ = (D*proj x z 0)^2+(D*proj x z 1)^2+(D*proj x z 2)^2 := by rw [sq_sum];grind
      _ = _ := by rw [v,v,v]; unfold sq dot; grind
  have hn : 0 ≤ D^2*sq x-4*D^2*sq (proj x z) := by
    rw [show 4*D^2*sq (proj x z)=4*(D^2*sq (proj x z)) by grind,hv]
    have := OrderedRing.mul_nonneg hx (Geometry.nn (sq x-sq z))
    have := OrderedRing.mul_nonneg hx (Geometry.nn (dot x z))
    unfold D; grind
  by_cases ok : 4*sq (proj x z) ≤ sq x
  · exact ok
  · have := OrderedRing.mul_pos (OrderedRing.sq_pos zero) (show 0 < 4*sq (proj x z)-sq x by grind)
    grind

-- No uniform monotonicity for two forces with history fixed:
-- h=1, s=0, A=1, B=3, all vectors collinear, equal plus/minus.
theorem frozen_history : let half := (1:K)/2
    half*(half+3*half)=1*(1+3*0) ∧ half≠1 := by
  have := Field.mul_inv_cancel (show (2:K)≠0 by grind)
  dsimp only;rw [Field.div_eq_mul_inv];grind
end Signal
#print axioms Signal.exact_step
#print axioms Signal.radial
#print axioms Signal.physical_pair
#print axioms Signal.star
#print axioms Signal.perp
#print axioms Signal.proj_scaled
#print axioms Signal.history
#print axioms Signal.factor
#print axioms Signal.positive
#print axioms Signal.signed_ratio
#print axioms Signal.edge_bound
#print axioms Signal.edge_squared
#print axioms Signal.side_bound
#print axioms Signal.frozen_history
