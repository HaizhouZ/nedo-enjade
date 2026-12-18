import Certified
import Gain
open Lean.Grind GraphBound Paths Certified
namespace Laws
variable {K : Type} [Field K] {n r : Nat}
set_option maxHeartbeats 1300000
def sc (e : K) (x : Signal n 3 K) := fun i j => e*x i j
def pull (p : Fin n → Fin n) (x : Signal n r K) := fun i => x (p i)
theorem map_scale (M : Matrix n K) (x : Signal n 3 K) (e : K) :
    act M (sc e x) = sc e (act M x) := by
  funext i k
  have h : (fun j => M i j * sc e x j k) =
        fun j => e * (M i j * x j k) + 0 * (M i j * x j k) := by
    funext j;unfold sc;grind
  change sum (fun j => M i j * sc e x j k) = e * sum (fun j => M i j * x j k)
  rw [h, Gain.sumlin];grind

theorem diag_scale (u : Fin n → K) (x : Signal n 3 K) (e : K) :
    diag u (sc e x) = sc e (diag u x) := by
  funext i k;unfold diag sc;grind

theorem act_reorder (M : Matrix n K) (x : Signal n 3 K)
    (p q : Fin n → Fin n) (qp : ∀ i, q (p i) = i) (pq : ∀ i, p (q i) = i) :
    act (reindex M p) (pull p x) = pull p (act M x) := by
  funext i k
  exact sum_reindex (fun j => M (p i) j * x j k) p q qp pq

open Frobenius
theorem hom (x h : Signal n 3 K) (e : K) (he : e ≠ 0) :
    activation (sc e x) (sc e h) = sc e (activation x h) := by
  have aux (X d : K) :
      (e*X)/(e^2*d) * e^2 = e*(X/d) := by
    by_cases hd : d=0
    · rw [hd];simp [Field.div_eq_mul_inv,Field.inv_zero];grind
    have n0 : e^2*d ≠ 0 := by grind
    have i1 := Field.mul_inv_cancel n0
    have i2 := Field.mul_inv_cancel hd
    have a : (e*X)/(e^2*d)*e^2 = ((e^2*d)*(e^2*d)⁻¹)*(e*X*d⁻¹) := by
      rw [Field.div_eq_mul_inv]
      have tmp : d*d⁻¹=1 := i2
      grind
    rw [a,i1,Field.div_eq_mul_inv];grind
  funext i k
  have norm (v u : Signal n 3 K) : dot (sc e v i) (sc e u i) = e^2 * dot (v i) (u i) := by
    unfold dot sc;grind
  change fuse (sc e x i) (sc e h i) k = e*fuse (x i) (h i) k
  unfold fuse sq
  rw [norm,norm,norm]
  have num : e^2*dot (x i) (x i)*sc e h i k -
      sc e x i k*(e^2*dot (x i) (h i))/2 =
      e*(dot (x i) (x i)*h i k-x i k*dot (x i) (h i)/2)*e^2 := by
    unfold sc;grind
  have den : e^2*dot (x i) (x i)+e^2*dot (h i) (h i) =
      e^2*(dot (x i) (x i)+dot (h i) (h i)) := by grind
  rw [num,den]
  have h1 := aux (dot (x i) (x i)*h i k-x i k*dot (x i) (h i)/2)
    (dot (x i) (x i)+dot (h i) (h i))
  simp only [Field.div_eq_mul_inv] at *
  grind

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]
  [DecidableLT K]
omit [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem scaled (G : Graph n K) (f : Signal n r K)
    (a : Fin r → K) (B : Matrix r K) (c : Fin r → K)
    (x s h : Signal n 3 K) (e : K) (he : e ≠ 0) :
    local2 G f a B c activation (sc e x) (sc e s) (sc e h) =
      sc e (local2 G f a B c activation x s h) := by
  have av (u v : Signal n 3 K) : average (sc e u) (sc e v) = sc e (average u v) := by
    funext i k;unfold sc average;grind
  unfold local2 output
  rw [hom _ _ _ he,hom _ _ _ he,av,av,diag_scale,diag_scale,map_scale,map_scale,map_scale]
  funext i k
  unfold sc
  grind

omit [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem equilibrium (G : Graph n K) (f : Signal n r K)
    (a : Fin r → K) (B : Matrix r K) (c : Fin r → K)
    (s h : Signal n 3 K) :
    local2 G f a B c activation (fun _ _ => 0) s h = fun _ _ => 0 := by
  let z : Signal n 3 K := fun _ _ => 0
  have ac (u : Signal n 3 K) : activation z u=z := by
    funext i;exact fuse_zero_current (u i)
  have av : average z z=z := by funext i k;unfold average z;grind
  have dg (u : Fin n → K) : diag u z=z := by funext i k;unfold diag z;grind
  have mp (M : Matrix n K) : act M z=z := by
    have hz : sc 0 z=z := by funext i k;unfold sc z;grind
    have hx := map_scale M z 0
    rw [hz] at hx
    rw [hx];funext i k;unfold sc z;grind
  change local2 G f a B c activation z s h=z
  unfold local2 output
  rw [ac,ac,av,dg,dg,mp,mp,mp]
  funext i k;unfold z;grind

omit [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K] in
theorem permute (G H : Graph n K) (f : Signal n r K)
    (a : Fin r → K) (B : Matrix r K) (c : Fin r → K)
    (x s h : Signal n 3 K) (p q : Fin n → Fin n)
    (qp : ∀ i, q (p i) = i) (pq : ∀ i, p (q i) = i)
    (adj : H.A = reindex G.A p) (rt : H.root=G.root) :
    local2 H (pull p f) a B c activation (pull p x) (pull p s) (pull p h) =
    pull p (local2 G f a B c activation x s h) := by
  have m : H.matrix = reindex G.matrix p := by
    unfold Graph.matrix; rw [adj,rt, P_reindex G.root G.A p q qp pq]
  have w : weighted (reindex G.matrix p) (pull p f) B =
    reindex (weighted G.matrix f B) p := rfl
  have av (v : Signal n 3 K) :
      average (pull p x) (activation (pull p x) (pull p v)) =
      pull p (average x (activation x v)) := rfl
  have dg (v : Signal n 3 K) :
      diag (vertex (pull p f) c) (pull p v) = pull p (diag (vertex f c) v) := rfl
  unfold local2 output
  rw [m,w,av,av,dg,act_reorder _ _ p q qp pq,act_reorder _ _ p q qp pq,
    act_reorder _ _ p q qp pq]
  rfl

theorem absolute_response (root : Sqrt K) (G : Graph n K)
    {f : Signal n r K} {a : Fin r → K} {B : Matrix r K} {c : Fin r → K}
    (hf : Simplex f) (w : Weights a B c) (x x' s h : Signal n 3 K) :
    let y := local2 G f a B c activation x s h
    let z := local2 G f a B c activation x' s h
    distanceSq x x' ≤ 576 * distanceSq y z ∧
    64 * distanceSq y z ≤ distanceSq x x' ∧
    distanceSq x x' ≤ 24 * Gain.prod (diff x x') (diff y z) ∧
    8 * distanceSq y z ≤ Gain.prod (diff x x') (diff y z) :=
  Gain.response _ _ _ _ (disk root G hf w x x' s h)
end Laws
#print axioms Laws.scaled
#print axioms Laws.permute
#print axioms Laws.equilibrium
#print axioms Laws.absolute_response
