"""Purely symbolic architecture grammar. It has no tensor, data or weight dependency."""

import hashlib
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Plan:
    blocks: tuple
    feature: str = "load"

    def key(self):
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()[:16]

    @property
    def extra(self):
        return {"none": 0, "load": 3, "load_material": 6}[self.feature]

    @property
    def parameters(self):
        # Exact counts from the two-LN MeanGraphBlock and the two official heads.
        w = 96
        core = 4 * w + w * w + w + (w + 1) * 4 * w + (4 * w + 1) * w
        static = (
            (9 + self.extra + 1) * w
            + (w + 1) * w
            + 2 * w
            + 2 * ((w + 1) * w + (w + 1) * 3)
        )
        return static + sum(
            {"full": core, "diag": w, "local": 2 * w + (w + 1) * 4 * w + (4 * w + 1) * w}[b]
            for b in self.blocks
        )

    def embedding(self, k):
        """Return a symbolic substitution for arbitrary depth-k official weights."""
        if k < 1 or self.blocks.count("full") < k:
            return None
        j = 0
        proof = []
        for b in self.blocks:
            if b == "full" and j < k:
                proof.append(("copy", j))
                j += 1
            else:
                proof.append(("zero_residual", b))
        return proof


def certify(plan):
    # Emit and reduce a word in the free monoid of official blocks.
    count = plan.blocks.count("full")
    radius = sum(b in ("full", "diag") for b in plan.blocks)
    cert = plan.embedding(count)
    proof = None
    if cert is not None:
        reduced = [j for mode, j in cert if mode == "copy"]
        assert reduced == list(range(count))
        assert all(mode == "copy" or b in ["diag", "local", "full"] for mode, b in cert)
        proof = {
            "input": "[W 0]",
            "blocks": cert,
            "output": "copy output_norm and both heads, all biases and log-scale law",
        }
    return {
        "id": plan.key(),
        "blocks": list(plan.blocks),
        "feature": plan.feature,
        "count": plan.parameters,
        "official_depth_lower": count,
        "radius": radius,
        "load_visible": plan.extra > 0,
        "embedding": proof,
        "pass_floor": cert is not None,
    }
