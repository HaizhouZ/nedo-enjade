from training.fb.dual_bsr import Dual
from training.enjade_matrix import apply_cloth_matrix_views
import torch
torch.manual_seed(42)
for n in (231,924,12000):
 views=[]
 for i in range(8):
  rows=torch.arange(n*4,dtype=torch.int32,device='cuda').reshape(n,4)
  rows[:,0]=torch.arange(n,device='cuda')*19
  rows[:,1]=rows[:,0]+torch.randint(0,20,(n,),device='cuda')
  m=torch.randint(n,(19*n,2),device='cuda',dtype=torch.int32)
  m[:,1]=torch.arange(n*19,device='cuda')*36+torch.randint(4,(n*19,),device='cuda')
  views.append((rows.flatten(),m,torch.randn(n*19*9,device='cuda'),torch.randn(n*3,6,device='cuda')))
 a=torch.arange(8,device='cuda')!=1
 views[1][0][1]=2**30
 u,v=torch.randn(2,8,n,3,device='cuda')
 d=Dual(views)
 def ref(x):return torch.stack([apply_cloth_matrix_views(vs,t,f) for vs,t,f in zip(views,x,a.int().split(1))])
 for x,y in zip((u,v),d(u,v,a)):
  r=ref(x);torch.testing.assert_close(y,r,atol=1e-5,rtol=1e-5);print(n,(y-r).abs().max().item())
