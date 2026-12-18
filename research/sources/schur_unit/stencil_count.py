import torch as t,numpy as np
from pathlib import Path
def run(k,j):
 a=t.load(f'../rotation_merit/frame{k}-{j}.pt',weights_only=False,map_location='cpu')
 p=a['pre'];q=p['packet'];ii=q[:,:4].contiguous().view(t.int32).long();w=q[:,4:8];n=13005
 live=(ii>=0)&(w!=0);free=live&(ii<n);cnt=free.sum(1);hi=t.where(live,ii,-1).amax(1)
 N=t.nn.functional.normalize(p['st'][:,4:7].double(),dim=1);f=q[:,8:11].double();ft=(f-N*(N*f).sum(1,keepdim=True)).norm(dim=1)
 s=w.double().square()*free;off=(s.sum(1).square()-s.square().sum(1)).clamp_min(0)
 K=q[:,11:17].double().square()@t.tensor([1.,2.,2.,1.,2.,1.],dtype=t.double)
 for tag,sel in [('ball',(hi>=n)&(hi<15567)),('cloth',hi<n)]:
  sel=sel&(cnt>0)&(ft>1e-10)
  yield [int(sel.sum()),int((sel&(cnt==1)).sum()),ft[sel].sum().item(),ft[sel&(cnt==1)].sum().item(),(K*off)[sel].sum().item(),(K*s.sum(1).square())[sel].sum().item()]
x=np.array([list(run(k,j)) for k in range(605,1201,5) for j in [1,5,15]]).sum(0)
print(x);print(x[:,1]/x[:,0],x[:,3]/x[:,2],x[:,4]/x[:,5])
