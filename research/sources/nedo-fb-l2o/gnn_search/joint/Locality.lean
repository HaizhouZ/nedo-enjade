import Effect
namespace Locality
-- The readout may use the full list of incoming messages but cannot know
-- another receiver's final readout. Sender histories are already local.
variable {I X M Y : Type}
def once (edges : I → List I) (msg : X → X → M) (read : X → List M → Y)
    (input : I → X) (i : I) :=
  read (input i) ((edges i).map fun j => msg (input j) (input i))

theorem outside (edges : I → List I) (msg : X → X → M) (read : X → List M → Y)
    (x z : I → X) (i : I) (self : x i = z i)
    (nbr : ∀ j, j ∈ edges i → x j = z j) :
    once edges msg read x i = once edges msg read z i := by
  unfold once
  rw [self]
  congr 1
  apply List.map_congr_left
  intro j hj
  rw [nbr j hj]

theorem isolate (edges : I → List I) (msg : X → X → M) (read : X → List M → Y)
    (x : I → X) (i : I) (h : edges i = []) :
    once edges msg read x i = read (x i) [] := by simp [once,h]

-- One evaluation per directed edge, a fixed number of tables and 6
-- history entries per vertex. Counts refer to the abstract program.
theorem arity (xs : List X) (msg : X → X → M) (x : X) :
    (xs.map fun u => msg u x).length = xs.length := by simp

def counts (n m v e : Nat) := (2*n^2+2*m^2+1,6*v,2*e)
theorem size (n m v e w f : Nat) :
    (counts n m v e).1=(counts n m w f).1 ∧
    (counts n m v e).2.1=6*v ∧ (counts n m v e).2.2=2*e := ⟨rfl,rfl,rfl⟩

-- Oracle calls for the observation only. No extra evaluation by the
-- readout. The external solver and its native transition are separate.
theorem same_input {G : Type} (obs : G → I → X) (g h : G) (eq : obs g = obs h)
    (edges : I → List I) (msg : X → X → M) (read : X → List M → Y) :
    once edges msg read (obs g) = once edges msg read (obs h) := by rw [eq]
end Locality
#print axioms Locality.outside
#print axioms Locality.isolate
#print axioms Locality.arity
#print axioms Locality.size
#print axioms Locality.same_input
