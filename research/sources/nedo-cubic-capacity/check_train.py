import os,sys
import torch,numpy as np
from pathlib import Path
from nedo.train import batch
from nedo.hard_ops import limit as slow
from nedo.collision.batch_dat import limit as fast
from nedo.nn.network import MeshGraph
from triton_graph import SymmetricTritonGraph
MeshGraph.neighbor_mean=SymmetricTritonGraph.neighbor_mean
records=[]
def guard(group,sizes,candidate,proposal):
    z,g=fast(group,sizes,candidate,proposal)
    ref,t=slow(group,sizes,candidate,proposal)
    mins=[]
    for e,xx in zip(group,z.split(sizes)):
        c=e.state.body_contact
        gap=((xx[:,None]-c.collision_points)*c.collision_normals).sum(-1)
        mins.append(gap.min())
    records.append(torch.stack([torch.stack(mins).min(),(z-ref).abs().max(),(g-t).abs().mean(),(g<.99).float().mean()]))
    return z,g
batch.limit=guard
from nedo.train import runner,load_train_config
cfg=load_train_config('hard_w96d1/train.yaml')
torch.cuda.set_per_process_memory_fraction(.22)
runner.train(cfg,Path('smoke'),steps=80)
a=torch.stack(records)
print('checks',len(a),'min_gap, max_position_diff, max_mean_gain_diff, max_damped_fraction',a[:,0].min(),a[:,1:].amax(0),flush=True)
assert a[:,0].min()>0 and a[:,1].max()<2e-6 and a[:,2].max()<1e-4
