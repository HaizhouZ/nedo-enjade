"""CPU only. Measure absolute response of the pre-existing two-head baseline.
The baseline is a diagnostic, never a parent or a source of learned weights.
"""
import sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path.home()/'Documents/nedo-official'),str(Path('../../official_repro/deps').resolve())]
from nedo.nn.network import LearnedOptimizer, MeshGraph, node_features
torch.set_num_threads(1)
ck=torch.load('../../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt',map_location='cpu',weights_only=True)
net=LearnedOptimizer(**ck['config']['network'])
net.load_state_dict(ck['network'],strict=True)
net.eval()
with torch.inference_mode():
    for f in sorted(Path('../feedback/raw').glob('val*.pt')):
        state=torch.load(f,map_location='cpu',weights_only=True)
        g=-state['b'][None]; n=g.size(1);p=torch.zeros(n,dtype=torch.bool)
        a,b=state['edges'];edges=torch.stack([torch.cat([a,b]),torch.cat([b,a])])
        graph=MeshGraph.build(edges,n)
        h=net.initial_history(g)
        one,history=net(gradient=g,history=h,pinned=p,graph=graph)
        two,_=net(gradient=2*g,history=h,pinned=p,graph=graph)
        assert torch.equal(one,two) and one.abs().max()>0
        hx,_=net(gradient=g,history=history,pinned=p,graph=graph)
        hy,_=net(gradient=2*g,history=history,pinned=p,graph=graph)
        subset=g.clone()
        subset[:,::4]*=2
        partial,_=net(gradient=subset,history=h,pinned=p,graph=graph)
        print(f.stem,'cold Δd',float((one-two).abs().max()),'local perturbation Δd',float((partial-one).norm()),'fixed synthetic history Δd',float((hx-hy).norm()))
