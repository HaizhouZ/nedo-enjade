from pathlib import Path
import torch
from nedo.nn.network import MeshGraph
from nedo.train import load_train_config
from triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
c=load_train_config('train.yaml')
assert c.train==load_train_config(Path.home()/'Documents/nedo-official/train.yaml').train
for p in sorted(Path('data').glob('*_data/nedo_garments/*.pt')):
 t=torch.load(p,weights_only=True);f=t['faces'].cuda();n=len(t['rest_pos'])
 ed=torch.cat([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);ed=torch.unique(ed.sort(dim=1).values,dim=0)
 loops=torch.arange(n,device='cuda')[:,None].expand(-1,2)
 g=MeshGraph.build(torch.cat([ed,ed.flip(1),loops]).T,n)
 x=torch.randn(n,96,device='cuda',requires_grad=True);dy=torch.randn_like(x)
 a=g.neighbor_mean(x);b=SymmetricTritonGraph.neighbor_mean(g,x)
 da=torch.autograd.grad(a,x,dy)[0];db=torch.autograd.grad(b,x,dy)[0]
 for u,v in [(a,b),(da,db)]:torch.testing.assert_close(u,v,atol=1e-6,rtol=1e-5)
 print(p.stem,n,float((a-b).abs().max()),float((da-db).abs().max()))
