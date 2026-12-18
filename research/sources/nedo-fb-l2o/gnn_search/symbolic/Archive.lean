import Containment
open Capacity
namespace Archive

example : count [.localMLP] = 0 := by decide
example : count [.localMLP] = 0 := by decide
example : count [.localMLP] = 0 := by decide
example : count [.diag] = 0 := by decide
example : count [.diag] = 0 := by decide
example : count [.diag] = 0 := by decide
example : count [.full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full] [p]) h = layer p h := by
  exact preserve layer [.full] [p] (by change 1 ≤ count [.full]; decide) h
example : count [.full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full] [p]) h = layer p h := by
  exact preserve layer [.full] [p] (by change 1 ≤ count [.full]; decide) h
example : count [.full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full] [p]) h = layer p h := by
  exact preserve layer [.full] [p] (by change 1 ≤ count [.full]; decide) h
example : count [.full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full] [p] (by change 1 ≤ count [.full, .full]; decide) h
example : count [.full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full] [p] (by change 1 ≤ count [.full, .full]; decide) h
example : count [.full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full] [p] (by change 1 ≤ count [.full, .full]; decide) h
example : count [.localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .full]; decide) h
example : count [.localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .full]; decide) h
example : count [.localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .full]; decide) h
example : count [.diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full] [p] (by change 1 ≤ count [.diag, .full]; decide) h
example : count [.diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full] [p] (by change 1 ≤ count [.diag, .full]; decide) h
example : count [.diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full] [p] (by change 1 ≤ count [.diag, .full]; decide) h
example : count [.full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP]; decide) h
example : count [.full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP]; decide) h
example : count [.full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP]; decide) h
example : count [.full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag] [p] (by change 1 ≤ count [.full, .diag]; decide) h
example : count [.full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag] [p] (by change 1 ≤ count [.full, .diag]; decide) h
example : count [.full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag] [p] (by change 1 ≤ count [.full, .diag]; decide) h
example : count [.full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag] [p] (by change 1 ≤ count [.full, .full, .diag]; decide) h
example : count [.full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag] [p] (by change 1 ≤ count [.full, .full, .diag]; decide) h
example : count [.full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag] [p] (by change 1 ≤ count [.full, .full, .diag]; decide) h
example : count [.localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .diag]; decide) h
example : count [.localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .diag]; decide) h
example : count [.localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .diag]; decide) h
example : count [.diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag] [p] (by change 1 ≤ count [.diag, .full, .diag]; decide) h
example : count [.diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag] [p] (by change 1 ≤ count [.diag, .full, .diag]; decide) h
example : count [.diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag] [p] (by change 1 ≤ count [.diag, .full, .diag]; decide) h
example : count [.full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .diag]; decide) h
example : count [.full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .diag]; decide) h
example : count [.full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .diag]; decide) h
example : count [.full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag] [p] (by change 1 ≤ count [.full, .diag, .diag]; decide) h
example : count [.full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag] [p] (by change 1 ≤ count [.full, .diag, .diag]; decide) h
example : count [.full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag] [p] (by change 1 ≤ count [.full, .diag, .diag]; decide) h
example : count [.full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full] [p] (by change 1 ≤ count [.full, .diag, .full]; decide) h
example : count [.full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full] [p] (by change 1 ≤ count [.full, .diag, .full]; decide) h
example : count [.full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full] [p] (by change 1 ≤ count [.full, .diag, .full]; decide) h
example : count [.full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .localMLP]; decide) h
example : count [.full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .localMLP]; decide) h
example : count [.full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .localMLP]; decide) h
example : count [.full, .full, .diag, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .full] [p] (by change 1 ≤ count [.full, .full, .diag, .full]; decide) h
example : count [.full, .full, .diag, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .full] [p] (by change 1 ≤ count [.full, .full, .diag, .full]; decide) h
example : count [.full, .full, .diag, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .full] [p] (by change 1 ≤ count [.full, .full, .diag, .full]; decide) h
example : count [.localMLP, .full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .full]; decide) h
example : count [.localMLP, .full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .full]; decide) h
example : count [.localMLP, .full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .full]; decide) h
example : count [.diag, .full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .full] [p] (by change 1 ≤ count [.diag, .full, .diag, .full]; decide) h
example : count [.diag, .full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .full] [p] (by change 1 ≤ count [.diag, .full, .diag, .full]; decide) h
example : count [.diag, .full, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .full] [p] (by change 1 ≤ count [.diag, .full, .diag, .full]; decide) h
example : count [.full, .localMLP, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .full]; decide) h
example : count [.full, .localMLP, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .full]; decide) h
example : count [.full, .localMLP, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .full]; decide) h
example : count [.full, .diag, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .full] [p] (by change 1 ≤ count [.full, .diag, .diag, .full]; decide) h
example : count [.full, .diag, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .full] [p] (by change 1 ≤ count [.full, .diag, .diag, .full]; decide) h
example : count [.full, .diag, .diag, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .full] [p] (by change 1 ≤ count [.full, .diag, .diag, .full]; decide) h
example : count [.full, .diag, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .full] [p] (by change 1 ≤ count [.full, .diag, .full, .full]; decide) h
example : count [.full, .diag, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .full] [p] (by change 1 ≤ count [.full, .diag, .full, .full]; decide) h
example : count [.full, .diag, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .full] [p] (by change 1 ≤ count [.full, .diag, .full, .full]; decide) h
example : count [.full, .diag, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .full]; decide) h
example : count [.full, .diag, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .full]; decide) h
example : count [.full, .diag, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .full]; decide) h
example : count [.full, .diag, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .full, .localMLP]; decide) h
example : count [.full, .diag, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .full, .localMLP]; decide) h
example : count [.full, .diag, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .full, .localMLP]; decide) h
example : count [.full, .diag, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .diag] [p] (by change 1 ≤ count [.full, .diag, .full, .diag]; decide) h
example : count [.full, .diag, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .diag] [p] (by change 1 ≤ count [.full, .diag, .full, .diag]; decide) h
example : count [.full, .diag, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .full, .diag] [p] (by change 1 ≤ count [.full, .diag, .full, .diag]; decide) h
example : count [.diag, .diag] = 0 := by decide
example : count [.diag, .diag] = 0 := by decide
example : count [.diag, .diag] = 0 := by decide
example : count [.diag, .localMLP] = 0 := by decide
example : count [.diag, .localMLP] = 0 := by decide
example : count [.diag, .localMLP] = 0 := by decide
example : count [.localMLP, .diag] = 0 := by decide
example : count [.localMLP, .diag] = 0 := by decide
example : count [.localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP] = 0 := by decide
example : count [.full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full] [p] (by change 1 ≤ count [.full, .full, .full]; decide) h
example : count [.full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full] [p] (by change 1 ≤ count [.full, .full, .full]; decide) h
example : count [.full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full] [p] (by change 1 ≤ count [.full, .full, .full]; decide) h
example : count [.full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP] [p] (by change 1 ≤ count [.full, .full, .localMLP]; decide) h
example : count [.full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP] [p] (by change 1 ≤ count [.full, .full, .localMLP]; decide) h
example : count [.full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP] [p] (by change 1 ≤ count [.full, .full, .localMLP]; decide) h
example : count [.full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full] [p] (by change 1 ≤ count [.full, .localMLP, .full]; decide) h
example : count [.full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full] [p] (by change 1 ≤ count [.full, .localMLP, .full]; decide) h
example : count [.full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full] [p] (by change 1 ≤ count [.full, .localMLP, .full]; decide) h
example : count [.full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP]; decide) h
example : count [.full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP]; decide) h
example : count [.full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP]; decide) h
example : count [.diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full] [p] (by change 1 ≤ count [.diag, .full, .full]; decide) h
example : count [.diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full] [p] (by change 1 ≤ count [.diag, .full, .full]; decide) h
example : count [.diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full] [p] (by change 1 ≤ count [.diag, .full, .full]; decide) h
example : count [.diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .localMLP]; decide) h
example : count [.diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .localMLP]; decide) h
example : count [.diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .localMLP]; decide) h
example : count [.diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full] [p] (by change 1 ≤ count [.diag, .diag, .full]; decide) h
example : count [.diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full] [p] (by change 1 ≤ count [.diag, .diag, .full]; decide) h
example : count [.diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full] [p] (by change 1 ≤ count [.diag, .diag, .full]; decide) h
example : count [.diag, .diag, .diag] = 0 := by decide
example : count [.diag, .diag, .diag] = 0 := by decide
example : count [.diag, .diag, .diag] = 0 := by decide
example : count [.diag, .diag, .localMLP] = 0 := by decide
example : count [.diag, .diag, .localMLP] = 0 := by decide
example : count [.diag, .diag, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .full]; decide) h
example : count [.diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .full]; decide) h
example : count [.diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .full]; decide) h
example : count [.diag, .localMLP, .diag] = 0 := by decide
example : count [.diag, .localMLP, .diag] = 0 := by decide
example : count [.diag, .localMLP, .diag] = 0 := by decide
example : count [.diag, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full] [p] (by change 1 ≤ count [.localMLP, .full, .full]; decide) h
example : count [.localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full] [p] (by change 1 ≤ count [.localMLP, .full, .full]; decide) h
example : count [.localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full] [p] (by change 1 ≤ count [.localMLP, .full, .full]; decide) h
example : count [.localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP]; decide) h
example : count [.localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP]; decide) h
example : count [.localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP]; decide) h
example : count [.localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .full]; decide) h
example : count [.localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .full]; decide) h
example : count [.localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .full]; decide) h
example : count [.localMLP, .diag, .diag] = 0 := by decide
example : count [.localMLP, .diag, .diag] = 0 := by decide
example : count [.localMLP, .diag, .diag] = 0 := by decide
example : count [.localMLP, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full]; decide) h
example : count [.localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full]; decide) h
example : count [.localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full]; decide) h
example : count [.localMLP, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.full, .full, .full, .full] = 4 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .full] [p] (by change 1 ≤ count [.full, .full, .full, .full]; decide) h
example : count [.full, .full, .full, .full] = 4 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .full] [p] (by change 1 ≤ count [.full, .full, .full, .full]; decide) h
example : count [.full, .full, .full, .full] = 4 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .full] [p] (by change 1 ≤ count [.full, .full, .full, .full]; decide) h
example : count [.full, .full, .full, .diag] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .diag] [p] (by change 1 ≤ count [.full, .full, .full, .diag]; decide) h
example : count [.full, .full, .full, .diag] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .diag] [p] (by change 1 ≤ count [.full, .full, .full, .diag]; decide) h
example : count [.full, .full, .full, .diag] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .diag] [p] (by change 1 ≤ count [.full, .full, .full, .diag]; decide) h
example : count [.full, .full, .full, .localMLP] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .localMLP] [p] (by change 1 ≤ count [.full, .full, .full, .localMLP]; decide) h
example : count [.full, .full, .full, .localMLP] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .localMLP] [p] (by change 1 ≤ count [.full, .full, .full, .localMLP]; decide) h
example : count [.full, .full, .full, .localMLP] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .full, .localMLP] [p] (by change 1 ≤ count [.full, .full, .full, .localMLP]; decide) h
example : count [.full, .full, .diag, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .diag] [p] (by change 1 ≤ count [.full, .full, .diag, .diag]; decide) h
example : count [.full, .full, .diag, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .diag] [p] (by change 1 ≤ count [.full, .full, .diag, .diag]; decide) h
example : count [.full, .full, .diag, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .diag] [p] (by change 1 ≤ count [.full, .full, .diag, .diag]; decide) h
example : count [.full, .full, .diag, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .full, .diag, .localMLP]; decide) h
example : count [.full, .full, .diag, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .full, .diag, .localMLP]; decide) h
example : count [.full, .full, .diag, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .full, .diag, .localMLP]; decide) h
example : count [.full, .full, .localMLP, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .full] [p] (by change 1 ≤ count [.full, .full, .localMLP, .full]; decide) h
example : count [.full, .full, .localMLP, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .full] [p] (by change 1 ≤ count [.full, .full, .localMLP, .full]; decide) h
example : count [.full, .full, .localMLP, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .full] [p] (by change 1 ≤ count [.full, .full, .localMLP, .full]; decide) h
example : count [.full, .full, .localMLP, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .full, .localMLP, .diag]; decide) h
example : count [.full, .full, .localMLP, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .full, .localMLP, .diag]; decide) h
example : count [.full, .full, .localMLP, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .full, .localMLP, .diag]; decide) h
example : count [.full, .full, .localMLP, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .full, .localMLP, .localMLP]; decide) h
example : count [.full, .full, .localMLP, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .full, .localMLP, .localMLP]; decide) h
example : count [.full, .full, .localMLP, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .full, .localMLP, .localMLP]; decide) h
example : count [.full, .diag, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .diag] [p] (by change 1 ≤ count [.full, .diag, .diag, .diag]; decide) h
example : count [.full, .diag, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .diag] [p] (by change 1 ≤ count [.full, .diag, .diag, .diag]; decide) h
example : count [.full, .diag, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .diag] [p] (by change 1 ≤ count [.full, .diag, .diag, .diag]; decide) h
example : count [.full, .diag, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .diag, .localMLP]; decide) h
example : count [.full, .diag, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .diag, .localMLP]; decide) h
example : count [.full, .diag, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .diag, .localMLP]; decide) h
example : count [.full, .diag, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .diag]; decide) h
example : count [.full, .diag, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .diag]; decide) h
example : count [.full, .diag, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .diag]; decide) h
example : count [.full, .diag, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .localMLP]; decide) h
example : count [.full, .diag, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .localMLP]; decide) h
example : count [.full, .diag, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .diag, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .diag, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .diag, .localMLP, .localMLP]; decide) h
example : count [.full, .localMLP, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .full] [p] (by change 1 ≤ count [.full, .localMLP, .full, .full]; decide) h
example : count [.full, .localMLP, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .full] [p] (by change 1 ≤ count [.full, .localMLP, .full, .full]; decide) h
example : count [.full, .localMLP, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .full] [p] (by change 1 ≤ count [.full, .localMLP, .full, .full]; decide) h
example : count [.full, .localMLP, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .full, .diag]; decide) h
example : count [.full, .localMLP, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .full, .diag]; decide) h
example : count [.full, .localMLP, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .full, .diag]; decide) h
example : count [.full, .localMLP, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .full, .localMLP]; decide) h
example : count [.full, .localMLP, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .full, .localMLP]; decide) h
example : count [.full, .localMLP, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .full, .localMLP]; decide) h
example : count [.full, .localMLP, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .diag]; decide) h
example : count [.full, .localMLP, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .diag]; decide) h
example : count [.full, .localMLP, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .diag]; decide) h
example : count [.full, .localMLP, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .localMLP]; decide) h
example : count [.full, .localMLP, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .localMLP]; decide) h
example : count [.full, .localMLP, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .diag, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .diag, .localMLP]; decide) h
example : count [.full, .localMLP, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .full]; decide) h
example : count [.full, .localMLP, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .full]; decide) h
example : count [.full, .localMLP, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .full]; decide) h
example : count [.full, .localMLP, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .diag]; decide) h
example : count [.full, .localMLP, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .diag]; decide) h
example : count [.full, .localMLP, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .diag] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .diag]; decide) h
example : count [.full, .localMLP, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .localMLP]; decide) h
example : count [.full, .localMLP, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .localMLP]; decide) h
example : count [.full, .localMLP, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.full, .localMLP, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.full, .localMLP, .localMLP, .localMLP] [p] (by change 1 ≤ count [.full, .localMLP, .localMLP, .localMLP]; decide) h
example : count [.diag, .full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .full] [p] (by change 1 ≤ count [.diag, .full, .full, .full]; decide) h
example : count [.diag, .full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .full] [p] (by change 1 ≤ count [.diag, .full, .full, .full]; decide) h
example : count [.diag, .full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .full] [p] (by change 1 ≤ count [.diag, .full, .full, .full]; decide) h
example : count [.diag, .full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .diag] [p] (by change 1 ≤ count [.diag, .full, .full, .diag]; decide) h
example : count [.diag, .full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .diag] [p] (by change 1 ≤ count [.diag, .full, .full, .diag]; decide) h
example : count [.diag, .full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .diag] [p] (by change 1 ≤ count [.diag, .full, .full, .diag]; decide) h
example : count [.diag, .full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .full, .localMLP]; decide) h
example : count [.diag, .full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .full, .localMLP]; decide) h
example : count [.diag, .full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .full, .localMLP]; decide) h
example : count [.diag, .full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .diag] [p] (by change 1 ≤ count [.diag, .full, .diag, .diag]; decide) h
example : count [.diag, .full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .diag] [p] (by change 1 ≤ count [.diag, .full, .diag, .diag]; decide) h
example : count [.diag, .full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .diag] [p] (by change 1 ≤ count [.diag, .full, .diag, .diag]; decide) h
example : count [.diag, .full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .diag, .localMLP]; decide) h
example : count [.diag, .full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .diag, .localMLP]; decide) h
example : count [.diag, .full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .diag, .localMLP]; decide) h
example : count [.diag, .full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .full]; decide) h
example : count [.diag, .full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .full]; decide) h
example : count [.diag, .full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .full]; decide) h
example : count [.diag, .full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .diag]; decide) h
example : count [.diag, .full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .diag]; decide) h
example : count [.diag, .full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .diag]; decide) h
example : count [.diag, .full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .localMLP]; decide) h
example : count [.diag, .full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .localMLP]; decide) h
example : count [.diag, .full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.diag, .full, .localMLP, .localMLP]; decide) h
example : count [.diag, .diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .full] [p] (by change 1 ≤ count [.diag, .diag, .full, .full]; decide) h
example : count [.diag, .diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .full] [p] (by change 1 ≤ count [.diag, .diag, .full, .full]; decide) h
example : count [.diag, .diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .full] [p] (by change 1 ≤ count [.diag, .diag, .full, .full]; decide) h
example : count [.diag, .diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .diag] [p] (by change 1 ≤ count [.diag, .diag, .full, .diag]; decide) h
example : count [.diag, .diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .diag] [p] (by change 1 ≤ count [.diag, .diag, .full, .diag]; decide) h
example : count [.diag, .diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .diag] [p] (by change 1 ≤ count [.diag, .diag, .full, .diag]; decide) h
example : count [.diag, .diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .diag, .full, .localMLP]; decide) h
example : count [.diag, .diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .diag, .full, .localMLP]; decide) h
example : count [.diag, .diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .diag, .full, .localMLP]; decide) h
example : count [.diag, .diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .diag, .full] [p] (by change 1 ≤ count [.diag, .diag, .diag, .full]; decide) h
example : count [.diag, .diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .diag, .full] [p] (by change 1 ≤ count [.diag, .diag, .diag, .full]; decide) h
example : count [.diag, .diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .diag, .full] [p] (by change 1 ≤ count [.diag, .diag, .diag, .full]; decide) h
example : count [.diag, .diag, .diag, .diag] = 0 := by decide
example : count [.diag, .diag, .diag, .diag] = 0 := by decide
example : count [.diag, .diag, .diag, .diag] = 0 := by decide
example : count [.diag, .diag, .diag, .localMLP] = 0 := by decide
example : count [.diag, .diag, .diag, .localMLP] = 0 := by decide
example : count [.diag, .diag, .diag, .localMLP] = 0 := by decide
example : count [.diag, .diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .diag, .localMLP, .full]; decide) h
example : count [.diag, .diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .diag, .localMLP, .full]; decide) h
example : count [.diag, .diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .diag, .localMLP, .full]; decide) h
example : count [.diag, .diag, .localMLP, .diag] = 0 := by decide
example : count [.diag, .diag, .localMLP, .diag] = 0 := by decide
example : count [.diag, .diag, .localMLP, .diag] = 0 := by decide
example : count [.diag, .diag, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .diag, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .diag, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .full]; decide) h
example : count [.diag, .localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .full]; decide) h
example : count [.diag, .localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .full]; decide) h
example : count [.diag, .localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .diag]; decide) h
example : count [.diag, .localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .diag]; decide) h
example : count [.diag, .localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .diag]; decide) h
example : count [.diag, .localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .localMLP]; decide) h
example : count [.diag, .localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .localMLP]; decide) h
example : count [.diag, .localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.diag, .localMLP, .full, .localMLP]; decide) h
example : count [.diag, .localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .diag, .full]; decide) h
example : count [.diag, .localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .diag, .full]; decide) h
example : count [.diag, .localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .diag, .full]; decide) h
example : count [.diag, .localMLP, .diag, .diag] = 0 := by decide
example : count [.diag, .localMLP, .diag, .diag] = 0 := by decide
example : count [.diag, .localMLP, .diag, .diag] = 0 := by decide
example : count [.diag, .localMLP, .diag, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .diag, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .diag, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .localMLP, .full]; decide) h
example : count [.diag, .localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .localMLP, .full]; decide) h
example : count [.diag, .localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.diag, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.diag, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.diag, .localMLP, .localMLP, .full]; decide) h
example : count [.diag, .localMLP, .localMLP, .diag] = 0 := by decide
example : count [.diag, .localMLP, .localMLP, .diag] = 0 := by decide
example : count [.diag, .localMLP, .localMLP, .diag] = 0 := by decide
example : count [.diag, .localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.diag, .localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .full] [p] (by change 1 ≤ count [.localMLP, .full, .full, .full]; decide) h
example : count [.localMLP, .full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .full] [p] (by change 1 ≤ count [.localMLP, .full, .full, .full]; decide) h
example : count [.localMLP, .full, .full, .full] = 3 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .full] [p] (by change 1 ≤ count [.localMLP, .full, .full, .full]; decide) h
example : count [.localMLP, .full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .full, .diag]; decide) h
example : count [.localMLP, .full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .full, .diag]; decide) h
example : count [.localMLP, .full, .full, .diag] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .full, .diag]; decide) h
example : count [.localMLP, .full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .full, .localMLP]; decide) h
example : count [.localMLP, .full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .full, .localMLP]; decide) h
example : count [.localMLP, .full, .full, .localMLP] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .full, .localMLP]; decide) h
example : count [.localMLP, .full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .diag]; decide) h
example : count [.localMLP, .full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .diag]; decide) h
example : count [.localMLP, .full, .diag, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .diag]; decide) h
example : count [.localMLP, .full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .localMLP]; decide) h
example : count [.localMLP, .full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .localMLP]; decide) h
example : count [.localMLP, .full, .diag, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .diag, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .diag, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .diag, .localMLP]; decide) h
example : count [.localMLP, .full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .full]; decide) h
example : count [.localMLP, .full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .full]; decide) h
example : count [.localMLP, .full, .localMLP, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .full]; decide) h
example : count [.localMLP, .full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .diag]; decide) h
example : count [.localMLP, .full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .diag]; decide) h
example : count [.localMLP, .full, .localMLP, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .diag] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .diag]; decide) h
example : count [.localMLP, .full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .localMLP]; decide) h
example : count [.localMLP, .full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .localMLP]; decide) h
example : count [.localMLP, .full, .localMLP, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .full, .localMLP, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .full, .localMLP, .localMLP] [p] (by change 1 ≤ count [.localMLP, .full, .localMLP, .localMLP]; decide) h
example : count [.localMLP, .diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .full]; decide) h
example : count [.localMLP, .diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .full]; decide) h
example : count [.localMLP, .diag, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .full]; decide) h
example : count [.localMLP, .diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .diag]; decide) h
example : count [.localMLP, .diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .diag]; decide) h
example : count [.localMLP, .diag, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .diag]; decide) h
example : count [.localMLP, .diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .localMLP]; decide) h
example : count [.localMLP, .diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .localMLP]; decide) h
example : count [.localMLP, .diag, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .diag, .full, .localMLP]; decide) h
example : count [.localMLP, .diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .diag, .full]; decide) h
example : count [.localMLP, .diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .diag, .full]; decide) h
example : count [.localMLP, .diag, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .diag, .full]; decide) h
example : count [.localMLP, .diag, .diag, .diag] = 0 := by decide
example : count [.localMLP, .diag, .diag, .diag] = 0 := by decide
example : count [.localMLP, .diag, .diag, .diag] = 0 := by decide
example : count [.localMLP, .diag, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .localMLP, .full]; decide) h
example : count [.localMLP, .diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .localMLP, .full]; decide) h
example : count [.localMLP, .diag, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .diag, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .diag, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .diag, .localMLP, .full]; decide) h
example : count [.localMLP, .diag, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .diag, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .diag, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .diag, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .diag, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .full]; decide) h
example : count [.localMLP, .localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .full]; decide) h
example : count [.localMLP, .localMLP, .full, .full] = 2 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .full]; decide) h
example : count [.localMLP, .localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .diag]; decide) h
example : count [.localMLP, .localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .diag]; decide) h
example : count [.localMLP, .localMLP, .full, .diag] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .diag] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .diag] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .diag]; decide) h
example : count [.localMLP, .localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .localMLP]; decide) h
example : count [.localMLP, .localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .localMLP]; decide) h
example : count [.localMLP, .localMLP, .full, .localMLP] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .full, .localMLP] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .full, .localMLP] [p] (by change 1 ≤ count [.localMLP, .localMLP, .full, .localMLP]; decide) h
example : count [.localMLP, .localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .diag, .full]; decide) h
example : count [.localMLP, .localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .diag, .full]; decide) h
example : count [.localMLP, .localMLP, .diag, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .diag, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .diag, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .diag, .full]; decide) h
example : count [.localMLP, .localMLP, .diag, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .diag, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .diag, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .diag, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .localMLP, .full]; decide) h
example : count [.localMLP, .localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .localMLP, .full]; decide) h
example : count [.localMLP, .localMLP, .localMLP, .full] = 1 := by decide
example {B H : Type} (layer : B → H → H) (p : B) (h : H) :
    run layer (bind [.localMLP, .localMLP, .localMLP, .full] [p]) h = layer p h := by
  exact preserve layer [.localMLP, .localMLP, .localMLP, .full] [p] (by change 1 ≤ count [.localMLP, .localMLP, .localMLP, .full]; decide) h
example : count [.localMLP, .localMLP, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP, .diag] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP, .localMLP] = 0 := by decide
example : count [.localMLP, .localMLP, .localMLP, .localMLP] = 0 := by decide
end Archive
