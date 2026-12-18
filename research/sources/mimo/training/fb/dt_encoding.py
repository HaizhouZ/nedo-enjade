"""Time conditioning only. The simulator always uses the physical time step."""
import math


def encode_dt(hz, mode="log"):
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError(f"Invalid frequency {hz}")
    if mode == "log":
        return math.log2(120 / hz) / 2
    if mode == "linear":
        return 30.0 / hz
    raise ValueError(f"Unknown dt encoding {mode!r}")


def checkpoint_encoding(state):
    mode = state.get("dt_encoding", state.get("config", {}).get("dt_encoding", "log"))
    encode_dt(120, mode)
    return mode
