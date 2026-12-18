import torch as t
from teacher import inverse_action
t.set_default_dtype(t.float64)
A=t.eye(6)
A[:2,:2]=t.tensor([[1.,2.],[2.,20.]])
S=t.eye(6)[[0,2,3]].reshape(3,1,2,3)
def apply(v):return (v.reshape(-1,6)@A.T).reshape_as(v)
Y=apply(S)
f=t.tensor([1.,.5,0.,0.,0.,0.]).view(1,2,3)
Bf,rank,cover,gamma=inverse_action(S,Y,f)
for s,y in zip(S,Y): t.testing.assert_close(inverse_action(S,Y,y)[0],s)
assert t.linalg.eigvalsh(A).min()>0
print('rank, coverage, gamma',rank.item(),cover.item(),gamma.item())
print('Bf',Bf,'A Bf',apply(Bf))
print('loss derivative along -Bf',-(f*apply(Bf)).sum().item())
print('loss before/after',.5*f.square().sum().item(),.5*(f-.01*apply(Bf)).square().sum().item())
assert (f*apply(Bf)).sum()<0
