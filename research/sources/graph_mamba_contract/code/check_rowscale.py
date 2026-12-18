import torch
from rowscale import rowscale
torch.manual_seed(317)
torch.set_default_device("cuda")
n=27
rows=torch.zeros(4*n,dtype=torch.int32)
meta=[]
data=[]
local=torch.randn(n*3,6)
ref=local[:,3:].abs().sum(1).reshape(n,3)
for i in range(n):
    rows[4*i]=len(meta)
    for j in range(i):
        block=torch.randn(3,3)
        mode=(i+j)%4
        meta.append((j,len(data)*4+mode))
        if mode>=2:
            data+=block.triu()[torch.triu(torch.ones_like(block,dtype=torch.bool))].tolist()
            block=block.triu()+block.triu(1).T
        else:
            data+=block.flatten().tolist()
            if mode: block=block.T
        ref[i]+=block.abs().sum(1)
    rows[4*i+1]=len(meta)
views=(rows,torch.tensor(meta,dtype=torch.int32),torch.tensor(data),local)
result=rowscale(views,n,torch.tensor([1],dtype=torch.int32))
torch.testing.assert_close(result,ref)
assert rowscale(views,n,torch.tensor([0],dtype=torch.int32)).count_nonzero()==0
print('relative error',float((result-ref).norm()/ref.norm()))
