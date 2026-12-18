"""Frozen-weight calibration of the 500k two-head NeDO-FB archive.

These are explicitly inference variants. Loading a new run or resuming training
uses model.load_eval or protocol.read instead and cannot activate these options.
"""
import hashlib
from pathlib import Path
import torch
from .model import DualHead

VARIANTS = ("calibrated", "bounded", "bounded100", "unit", "separate", "current")
ARCHIVE_SHA256 = "dd1160219532f39bc77e55ca3f90bae24718b39e58dc1018f86235d608b5e493"


def load_calibrated(path, variant, device="cuda"):
    """Return the archived model and step with an explicit inference calibration."""
    if variant not in VARIANTS:
        raise ValueError(f"Choose one of {VARIANTS}")
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the archived 500k checkpoint used in the paired study")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = DualHead().to(device)
    net.tail_calibration = variant != "calibrated"
    net.protect_current = variant == "current"
    net.unit_calibration = variant == "unit"
    net.separate_local = variant == "separate"
    if variant == "bounded100":
        net.initial_scale = 1e-4
    net.load_state_dict(checkpoint["network"], strict=True)
    return net.eval(), 500000
