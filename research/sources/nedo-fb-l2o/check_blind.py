"""Structural probe using the first shared example as a 3-D vector channel.
No extra directional inputs. This is not a replay of cloth dynamics."""
import torch
from training.nedo_fb.policy import Policy

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

class Triangle:
    def neighbor_mean(self, x):
        return (x.roll(1, 0) + x.roll(-1, 0)) * 0.5

A = torch.tensor([[2.,1.,1.],[1.,3.5,.5],[1.,.5,1.5]])
x = torch.tensor([4.,-2.,-6.])/12
x0 = x + torch.tensor([.5,0.,0.])
s = x-x0
g0 = A@x0
g = A@x
assert torch.allclose(g0, torch.tensor([1.,0.,0.]))
assert torch.allclose(g, torch.tensor([0.,-.5,-.5]))
swap = torch.tensor([0,2,1])
A2 = A[swap][:,swap]
# Same first two gradients for the mirrored quadratic in displacement coordinates.
assert torch.allclose(A2@s, g-g0)
for step in [350000,500000]:
    model = Policy()
    model.load_state_dict(torch.load(f"observed/run/weights_{step}.pt", weights_only=True,map_location="cpu")["network"])
    h=torch.zeros(1,3,24)
    h[...,:3]=torch.tensor([1.,0.,0.])
    h[...,3:6]=s
    vec=torch.tensor([0.,-.5,-.5]).expand(1,3,3).clone()
    q=torch.tensor([.5,.5,0.]).expand_as(vec)
    d=model(gradient=vec,history=h,q=q,pinned=torch.zeros(1,3,1,dtype=torch.bool),graph=Triangle(),root=None)[0,0]
    diff=d[1]-d[2]
    grads=torch.autograd.grad(diff,tuple(model.parameters()))
    mx=max(float(t.abs().max()) for t in grads)
    assert diff.item()==0 and mx<1e-14
    print(step,"output",d.detach().tolist(),"d2-d3",diff.item(),"max |parameter derivative of d2-d3|",mx)
print("target",(-x).tolist(),"target difference",float(x[2]-x[1]))
print("mirrored optimum for same gradients",torch.linalg.solve(A2,-g).tolist())
