"""Check scatter of SOC magnitudes against a dense PyTorch reference."""
from types import SimpleNamespace as Box
from contact_scale import add_sensitivity
import torch
torch.manual_seed(317)
torch.set_default_device('cuda')
n,N=803,877
cap=1500
contacts={}
expected=[]
for i in range(4):
    k=torch.randn(cap,12)
    idx=torch.randint(-1,N,(cap,4),dtype=torch.int32)
    packet=torch.randn(cap,20)
    packet[:,:4]=idx.view(torch.float32)
    c=torch.rand(cap)-.1
    ids=torch.randperm(cap,dtype=torch.int32)
    status=torch.tensor([0,cap-5],dtype=torch.int32)
    active=torch.randint(0,2,(2,N),dtype=torch.int32)
    pb=torch.randn(2*N,12)
    pc=torch.randn(2,N)
    op=Box(inputs=(status,ids,None,None,None,c,packet),plane=(None,active,None,pc),N=N,p=2,pb=pb,cap=cap,B=k)
    contacts[i]=op
    ref=(pb[:,3:].norm(dim=1).view(2,N)*(active>0)*(pc>0)).sum(0)[:n].clone()
    ok=((idx>=0)&(idx<n)&(c[:,None]>0))
    ok[ids[-5:].long()]=False
    val=k[:,3:].norm(dim=1,keepdim=True)*packet[:,4:8].square()
    ref.index_add_(0,idx[ok].long(),val[ok])
    expected.append(ref)
world=Box(b=4,n=n,local=Box(contacts=contacts),sel=torch.tensor([3,0,2,1]))
ref=torch.stack(expected)[world.sel]
test=add_sensitivity(world,ref).squeeze(-1)
torch.testing.assert_close(ref,test,rtol=2e-6,atol=1e-6)
print('SOC scaling scatter relative error',float((ref-test).norm()/ref.norm()))
