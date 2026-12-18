import torch as t
from teacher import Teacher,inverse_action
t.set_num_threads(1)
t.manual_seed(317)
for dtype in [t.float64,t.float32]:
    A=t.tensor([[5.,1.,-1.],[-2.,3.,1.],[1.,-1.,2.]],dtype=dtype)
    s=t.eye(3,dtype=dtype)[:,None,None,:]
    y=s@A.T
    f=t.randn(1,1,3,dtype=dtype)
    for k in (1,2,3):
        S=s[:k,0,0].T; Y=y[:k,0,0].T
        a,rank,cov,g=inverse_action(s[:k],y[:k],f)
        B=g.item()*t.eye(3,dtype=dtype)+(S-g.item()*Y)@t.linalg.pinv(Y)
        t.testing.assert_close(a,f@B.T)
        t.testing.assert_close(B@Y,S)
        assert rank.item()==k
        if k==3:t.testing.assert_close(a@A.T,f)
    teacher=Teacher(t.zeros(3,1,3,dtype=dtype))
    for k in range(3):
        idx=t.tensor([2,0])
        a,l,m,ok=teacher.step(idx,s[k].expand(2,-1,-1),y[k].expand(2,-1,-1),f.expand(2,-1,-1),t.tensor([True,False]))
        assert m[0].item()==k+1 and not teacher.buffer[:2].any()
        assert a[1].abs().sum()==0
    teacher.reset([2]);assert not teacher.buffer.any()
    a,k,_,_=inverse_action([s[0],s[0],s[0]*0],[y[0],y[0],y[0]*0],f)
    assert k.item()==1 and t.isfinite(a).all()
    x=t.randn_like(a,requires_grad=True)
    target=(x-a).detach()
    t.testing.assert_close(t.autograd.grad(.5*(x-target).square().sum(),x)[0],a)
    print(dtype,'PASS')
