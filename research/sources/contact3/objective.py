"""One frozen pre-update primal Schur system per world, no solve or dual VJP."""
import torch
from training.enjade_matrix import apply_cloth_matrix_views,cloth_matrix_views

def action(views,full,enabled,sel,idx):
    # Mask at kernel entry. Invalid BSR rows must never be dereferenced.
    images=[apply_cloth_matrix_views(v,d,e) for v,d,e in zip(views,full.unbind(),enabled.to(torch.int32).split(1),strict=True)]
    return torch.stack(images).index_select(0,sel).index_select(1,idx)

def quadratic(dx,hd,b):
    linear=(dx*b).sum((1,2))
    curvature=(dx*hd).sum((1,2))
    return .5*curvature-linear,hd-b,linear,curvature
