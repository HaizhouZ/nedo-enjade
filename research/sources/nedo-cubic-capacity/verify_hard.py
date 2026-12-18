import torch,warp as wp,numpy as np
from nedo.energy.contact import contact_potential
from nedo.hard_ops import bound
from types import SimpleNamespace
@wp.kernel
def run(x: wp.array[float],val: wp.array[float],load: wp.array[float]):
    i=wp.tid()
    e,f=contact_potential(x[i],.002,1000.)
    val[i]=e
    load[i]=f
def reference(x):
    r=.002; k=1000.; h=.001
    return k*np.maximum(r-x,0.)**3/(3*r) - k*np.maximum(h-x,0.)**2*np.log(x/h)
if __name__=='__main__':
 wp.init()
 x=np.array([.000001,.00001,.00005,.0001,.00025,.0005,.0009,.000999,.001,.001001,.0015,.00199,.0021])
 t=wp.array(np.r_[x,0.,-.001].astype('f'),device='cuda:0',dtype=float)
 v=wp.empty_like(t);f=wp.empty_like(t)
 wp.launch(run,len(x)+2,inputs=[t,v,f],device=t.device)
 val=v.numpy();force=f.numpy()
 h=x*1.e-5
 fd=(reference(x-h)-reference(x+h))/(2*h)
 print('d E force FD',np.c_[x,val[:-2],force[:-2],fd])
 assert np.isinf(force[-2:]).all() and np.isinf(val[-2:]).all()
 np.testing.assert_allclose(val[:-2],reference(x),rtol=5e-5,atol=1e-11)
 np.testing.assert_allclose(force[:-2],fd,rtol=5e-5,atol=1e-7)
 y=torch.randn(30000,3,device='cuda')
 x=torch.rand_like(y)*.002
 n=torch.eye(3,device='cuda').expand(len(y),3,3)
 c=SimpleNamespace(collision_points=torch.zeros_like(n),collision_normals=n)
 assert (bound(x,y,c)>0).all()
 print('pass')
