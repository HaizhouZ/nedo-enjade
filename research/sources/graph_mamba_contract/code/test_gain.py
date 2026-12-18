import torch
from graph_policy import H,WIDTH,control_gain
torch.manual_seed(317)
for i in (10000,20000,30000):
    x=torch.load(f'diagnostic/weights_{i:06d}.pt',map_location='cpu',weights_only=True)
    o=x['network']['out.weight']
    w=x['network']['value.weight']
    a=w.reshape(WIDTH,H,6)
    v=torch.cat([a[:,:,:3].sum(1),a[:,:,3:].reshape(WIDTH,-1)],1)
    z=torch.cat([torch.ones(1,WIDTH),2*torch.rand(1000,WIDTH)])
    c=control_gain(z,o,w)
    y=(o[None]*c[:,None])@v
    assert y.flatten(1).norm(dim=-1).max()<=1.32001
    u=torch.randn(z.size(0),3+3*H)
    full=torch.cat((u[:,None,:3].expand(-1,H,-1),u[:,3:].reshape(-1,H,3)),2).flatten(1)
    out=((full@w.T)*c)@o.T
    torch.testing.assert_close(out,(y@u[:,:,None]).squeeze(-1))
    print(i,'unit gate gain',torch.linalg.svdvals(y[0])[0].item(),'max Frobenius',y.flatten(1).norm(dim=-1).max().item())
