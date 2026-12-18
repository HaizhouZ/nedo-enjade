"""One public loader for the frozen SOC-FB two-head solver."""
from pathlib import Path
import torch
from training.nedo_fb import fb
from training.nedo_fb.archive import load_calibrated,ARCHIVE_SHA256

ROOT=Path(__file__).resolve().parent
WEIGHTS=ROOT/'weights/soc_fb_500k.pt'
DEFAULT='bounded'
def load(device='cuda',*,profile=DEFAULT):
    if profile not in ('calibrated','bounded'):raise ValueError(profile)
    net,step=load_calibrated(WEIGHTS,profile,device)
    net.requires_grad_(False)
    net.restart_on_geometry=profile=='bounded'
    net.profile=profile
    return net

def metadata(net):
    return dict(profile=net.profile,sha256=ARCHIVE_SHA256,training_step=500000,hz=300,
                architecture='NeDO-FB 9-input 1-hop dual-head',initial_scale_m=net.initial_scale,
                restart_on_geometry=net.restart_on_geometry,native_pcg=False,line_search=False,
                post_trial_contact='SOC-FB',inference_only=True)
