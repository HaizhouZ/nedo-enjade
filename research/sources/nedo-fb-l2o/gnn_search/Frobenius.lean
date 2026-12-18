import Std

/-! An exact three-dimensional bound on the history message in review2.
No division is used in the matrix bound. The common denominator is
cleared separately, including the joint-zero branch of the program. -/
open Lean.Grind
namespace Frobenius

abbrev Vec (K : Type) := Fin 3 → K

variable {K : Type} [Field K]

def dot (x y : Vec K) := x 0 * y 0 + x 1 * y 1 + x 2 * y 2
def sq (x : Vec K) := dot x x
def distSq (x y : Vec K) := sq (fun i => x i - y i)

def fuse (x h : Vec K) (i : Fin 3) :=
  (sq x * h i - (x i * dot x h) / 2) / (sq x + sq h)

theorem fuse_zero_denom (x h : Vec K) (hz : sq x + sq h = 0) :
    fuse x h = fun _ => 0 := by
  funext i
  unfold fuse
  rw [hz, Field.div_eq_mul_inv, Field.inv_zero, Semiring.mul_zero]

theorem fuse_zero_history (x : Vec K) : fuse x (fun _ => 0) = fun _ => 0 := by
  funext i
  simp only [fuse, dot, Field.div_eq_mul_inv, Semiring.mul_zero]
  grind

theorem fuse_zero_current (h : Vec K) : fuse (fun _ => 0) h = fun _ => 0 := by
  funext i
  unfold fuse sq dot
  simp only [Field.div_eq_mul_inv, Semiring.zero_mul]
  grind

theorem dot_comm (x y : Vec K) : dot x y = dot y x := by
  unfold dot
  grind

theorem dist_identity (x y : Vec K) :
    distSq x y = sq x + sq y - 2 * dot x y := by
  unfold distSq sq dot
  grind

theorem sq_sum (x : Vec K) : sq x = (x 0)^2 + (x 1)^2 + (x 2)^2 := by
  unfold sq dot
  grind

section Order
variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

theorem sq_nonneg (x : Vec K) : 0 ≤ sq x := by
  rw [sq_sum]
  have s (i : Fin 3) : 0 ≤ (x i)^2 := OrderedRing.sq_nonneg
  have := s 0
  have := s 1
  have := s 2
  grind

theorem sq_eq_zero (x : Vec K) (h : sq x = 0) : ∀ i, x i = 0 := by
  rw [sq_sum] at h
  have s (i : Fin 3) : 0 ≤ (x i)^2 := OrderedRing.sq_nonneg
  have := s 0
  have := s 1
  have := s 2
  intro i
  have tri : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  have zero : (x i)^2 = 0 := by rcases tri with rfl | rfl | rfl <;> grind
  grind

-- Lagrange's identity makes the three nonnegative remainders explicit.
theorem cauchy (x y : Vec K) : (dot x y)^2 ≤ sq x * sq y := by
  have eq : sq x * sq y = (dot x y)^2 +
      (x 0*y 1 - x 1*y 0)^2 + (x 1*y 2 - x 2*y 1)^2 + (x 2*y 0 - x 0*y 2)^2 := by
    unfold sq dot
    grind
  have h1 : 0 ≤ (x 0*y 1 - x 1*y 0)^2 := OrderedRing.sq_nonneg
  have h2 : 0 ≤ (x 1*y 2 - x 2*y 1)^2 := OrderedRing.sq_nonneg
  have h3 : 0 ≤ (x 2*y 0 - x 0*y 2)^2 := OrderedRing.sq_nonneg
  rw [eq]
  grind
end Order

-- A row of a I + b x xᵀ + c y yᵀ, represented in the coordinate basis.
private def basis (i : Fin 3) : Vec K := fun j => if i = j then 1 else 0

private theorem basis_dot (i : Fin 3) (h : Vec K) : dot (basis i) h = h i := by
  have tri : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases tri with rfl | rfl | rfl <;>
    simp [dot, basis, Semiring.zero_mul, Semiring.one_mul] <;> grind

private def row (x y : Vec K) (a b c : K) (i : Fin 3) : Vec K :=
  fun j => a * basis i j + b * x i * x j + c * y i * y j

private theorem row_dot (x y : Vec K) (a b c : K) (i : Fin 3) (h : Vec K) :
    dot (row x y a b c i) h =
      a * h i + b * x i * dot x h + c * y i * dot y h := by
  have e := basis_dot i h
  unfold row dot at *
  grind

private theorem row_sq (x y : Vec K) (a b c : K) (i : Fin 3) :
    sq (row x y a b c i) =
      a^2 + (2*a*b+b^2*sq x)*(x i)^2 + (2*a*c+c^2*sq y)*(y i)^2 +
        2*b*c*dot x y*(x i*y i) := by
  unfold sq
  rw [row_dot, dot_comm x (row x y a b c i), row_dot,
    dot_comm y (row x y a b c i), row_dot, dot_comm y x]
  unfold row basis
  rw [if_pos rfl]
  grind

private theorem rows_sq (x y : Vec K) (a b c : K) :
    sq (row x y a b c 0) + sq (row x y a b c 1) + sq (row x y a b c 2) =
      3*a^2 + (2*a*b+b^2*sq x)*sq x + (2*a*c+c^2*sq y)*sq y +
        2*b*c*(dot x y)^2 := by
  simp only [row_sq]
  unfold sq dot
  grind

-- After multiplication by 2D the difference equals M h, where
-- M = 2H(X-Y)I - (Y+H)xxᵀ + (X+H)yyᵀ.
def M (x y h : Vec K) :=
  row x y (2 * sq h * (sq x - sq y)) (-(sq y + sq h)) (sq x + sq h)

private theorem simplify_energy (X Y H Z : K) :
    let a := 2*H*(X-Y)
    let b := -(Y+H)
    let c := X+H
    3*a^2 + (2*a*b+b^2*X)*X + (2*a*c+c^2*Y)*Y + 2*b*c*Z^2 =
      9*H^2*(X-Y)^2 + 2*((X+H)*(Y+H))*(X*Y-Z^2) := by
  dsimp
  grind

theorem matrix_energy (x y h : Vec K) :
    let X := sq x
    let Y := sq y
    let H := sq h
    let Z := dot x y
    let D := (X + H) * (Y + H)
    sq (M x y h 0) + sq (M x y h 1) + sq (M x y h 2) =
      9 * H^2 * (X-Y)^2 + 2 * D * (X*Y-Z^2) := by
  dsimp only [M]
  rw [rows_sq]
  exact simplify_energy _ _ _ _

variable [LE K] [LT K] [Std.LawfulOrderLT K] [Std.IsLinearOrder K] [OrderedRing K]

private theorem cancel_division (a b d : K) (hd : d ≠ 0) :
    2 * d * ((a - b/2)/d) = 2*a - b := by
  have hc := Field.mul_inv_cancel hd
  have two := Field.mul_inv_cancel (show (2 : K) ≠ 0 by grind)
  simp only [Field.div_eq_mul_inv]
  grind

-- When the denominator vanishes both vectors vanish. Retaining this
-- case allows the estimate to cover every pair, without exclusions.
theorem denom_zero (x h : Vec K) (hz : sq x + sq h = 0) :
    x = (fun _ => 0) ∧ h = (fun _ => 0) := by
  have hx := sq_nonneg x
  have hh := sq_nonneg h
  exact ⟨funext (sq_eq_zero x (by grind)), funext (sq_eq_zero h (by grind))⟩

theorem clear_fuse (x h : Vec K) (i : Fin 3) :
    2 * (sq x + sq h) * fuse x h i = 2 * (sq x * h i) - x i * dot x h := by
  by_cases hz : sq x + sq h = 0
  · have ht := fuse_zero_denom x h hz
    obtain ⟨hx, hh⟩ := denom_zero x h hz
    rw [ht, hx, hh]
    grind
  · exact cancel_division _ _ _ hz

theorem matrix_action (x y h : Vec K) (i : Fin 3) :
    2 * ((sq x + sq h) * (sq y + sq h)) * (fuse x h i - fuse y h i) =
      dot (M x y h i) h := by
  unfold M
  rw [row_dot]
  have hx := clear_fuse x h i
  have hy := clear_fuse y h i
  grind

theorem fuse_bound (x y h : Vec K) :
    let X := sq x
    let Y := sq y
    let H := sq h
    let Z := dot x y
    let D := (X + H) * (Y + H)
    4 * D^2 * distSq (fuse x h) (fuse y h) ≤
      H * (9 * H^2 * (X-Y)^2 + 2 * D * (X*Y-Z^2)) := by
  let D := (sq x + sq h) * (sq y + sq h)
  let z : Vec K := fun i => fuse x h i - fuse y h i
  have row_le (i : Fin 3) : (2 * D * z i)^2 ≤ sq (M x y h i) * sq h := by
    unfold D z
    rw [matrix_action x y h i]
    exact cauchy _ _
  have all : (2 * D * z 0)^2 + (2 * D * z 1)^2 + (2 * D * z 2)^2 ≤
      sq (M x y h 0) * sq h + sq (M x y h 1) * sq h + sq (M x y h 2) * sq h := by
    have := row_le 0
    have := row_le 1
    have := row_le 2
    grind
  have lhs : 4 * D^2 * sq z =
      (2 * D * z 0)^2 + (2 * D * z 1)^2 + (2 * D * z 2)^2 := by
    rw [sq_sum]
    grind
  have rhs (a b c t : K) : a*t + b*t + c*t = t*(a+b+c) := by grind
  rw [rhs, matrix_energy] at all
  rw [← lhs] at all
  exact all
end Frobenius

#print axioms Frobenius.fuse_zero_denom
#print axioms Frobenius.denom_zero
#print axioms Frobenius.fuse_zero_history
#print axioms Frobenius.matrix_action
#print axioms Frobenius.matrix_energy
#print axioms Frobenius.fuse_bound
