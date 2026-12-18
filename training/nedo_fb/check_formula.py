"""Match the two operations used in the GPU training seed to Natural.lean."""

import ast
from pathlib import Path

root = Path(__file__).parent
source = ast.parse((root / "soc.py").read_text())
function = next(f for f in source.body if getattr(f, "name", "") == "natural_increment")
[value] = function.body
expected = ast.parse("return (d * (0.5 * ad - b)).sum(), ad - b").body[0]
assert ast.dump(value) == ast.dump(expected)
lean = (root / "Natural.lean").read_text()
assert (
    "def runtimeValue (v av rhs : V n) : ℝ := ∑ i, v i * ((1/2 : ℝ) * av i - rhs i)"
    in lean
)
assert "def residual : V n := A d - b" in lean
print(
    "Matched natural_increment value and displacement seed to runtimeValue and residual."
)
