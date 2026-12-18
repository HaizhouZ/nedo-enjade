import os,sys,importlib.util,copy,json
from pathlib import Path
import fb,torch,numpy as np
from dataclasses import asdict
from training.triton_layer_norm import fuse_layer_norms
from fixed_sampler import RecordedClip
from nedo.state import History
old=importlib.util.spec_from_file_location('untouched','phase2/base/fixed_sampler.py')
base=importlib.util.module_from_spec(old)
old.loader.exec_module(base)
d=Path(os.environ['NEDO_DATASET'])
cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
sm=fb.RecordedRolloutSampler([d/x for x in (d/'recorded_roots.txt').read_text().splitlines()],split='train',seed=317,online_physics=True,quadratic=True)
net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train()
net.load_state_dict(torch.load('run/weights_200000.pt',map_location='cpu',weights_only=True)['network'])
fast=copy.deepcopy(net)
fuse_layer_norms(fast)
torch.manual_seed(317)
errors=[]
def test(key):
    path,meta=next(iter(sm.catalog[key].items()))
    a=base.RecordedClip(path,meta)
    b=sm.cache(key,path)
    for name in ('positions','velocities','targets','frames','pinned','rest','labels'):
        assert np.array_equal(getattr(a,name),getattr(b,name))
    assert len(a.fixed)==len(b.fixed)
    for (x,fx,tx),(y,fy,ty) in zip(a.fixed,b.fixed):
        assert (fx,tx)==(fy,ty) and np.array_equal(x.faces,y.faces) and np.array_equal(x.vertices,y.vertices)
    for clip in (a,b):clip.velocity_rate=.8
    for x,y in zip(a.historical_seed(1),b.historical_seed(1)): assert np.array_equal(x,y)
    faces=[];off=0
    for mesh,fixed,_ in b.fixed:
        if not fixed:
            faces.append(np.asarray(mesh.faces,dtype=np.int64)+off);off+=len(mesh.vertices)
    n=off
    f=torch.as_tensor(np.concatenate(faces),device='cuda')
    e=torch.cat([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    e=torch.unique(torch.cat([e,e.flip(1)]),dim=0)
    graph=fb.SymmetricTritonGraph.build(torch.cat([e+j*n for j in range(8)]).T,8*n)
    g=torch.randn(8,n,3,device='cuda')
    h=net.initial_history(g)
    h.last_gradient.normal_()
    h.last_update.normal_(std=1e-5)
    pinned=torch.zeros(n,dtype=torch.bool,device='cuda')
    seed=torch.randn_like(g)
    def backward(m):
        m.zero_grad(set_to_none=True)
        u,_=m(gradient=g,history=h,pinned=pinned,graph=graph)
        u.backward(seed)
        return u.detach(),torch.cat([p.grad.flatten() for p in m.parameters()])
    x,dx=backward(net);y,dy=backward(fast)
    err=((dx-dy).norm()/dx.norm()).item()
    assert torch.equal(x,y) and err<5e-6, (key,(x-y).abs().max(),err)
    errors.append(err)
    print(key,n,'input and step exact, param grad rel',err,flush=True)
for key in sorted(sm.catalog): test(key)
print('PASS',len(errors),max(errors),flush=True)
