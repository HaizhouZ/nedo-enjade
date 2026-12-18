"""Cooperate with the outer idle GPU guard at a completed update boundary."""

import os
from pathlib import Path


def requested():
    marker = os.getenv("GPU_YIELD_REQUEST")
    return bool(marker and Path(marker).exists())


def checkpoint_if_requested(save):
    if requested():
        save()
        print("Checkpoint committed. Yielding GPU.", flush=True)
        raise SystemExit(75)


def pause_if_requested(synchronize):
    """Acknowledge only after all streams on this device have drained."""
    marker = os.getenv("GPU_HOLD_REQUEST")
    if not marker or not os.path.exists(marker):
        return
    import time

    hold = Path(marker)
    ack = hold.with_suffix(".ack")
    synchronize()
    ack.touch()
    print("CUDA drained. Holding allocations.", flush=True)
    try:
        while hold.exists() and not requested():
            time.sleep(0.05)
    finally:
        ack.unlink(missing_ok=True)
    print("Leaving GPU hold.", flush=True)
