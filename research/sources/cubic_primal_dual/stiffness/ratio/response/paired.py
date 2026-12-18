from pathlib import Path
import sys,os,inspect,textwrap,csv
out=Path(__file__).resolve().parent
home=out.parents[3]/"nedo-cubic-capacity"
sys.path.insert(0,str(home.parent/'contact3/official_spin_audit/balance'))
from run import *
import nedo
import nedo.solver.graph as sg
job=sys.argv[1]
assert ('hard_src' in nedo.__file__)==job.startswith('hard'),nedo.__file__

model=w.network
w._fused_cache=None;w.iteration_graph=None
q=native(np.load(base/'rollout/PCG5x8_settled.npz')['q'])
saved=torch.from_numpy(np.load(home/'contraction/init.npy')).to(device)
P=A.P
print(P)
factor=float(os.environ.get("BARRIER","1"))
hard=job.startswith('hard')
model.load_state_dict(load(home/job/'run/weights_500000.pt')['network']);model.eval()
xyz=[];planes=[];keep=[];raw=[]
shared=np.load(out/'fb.npy')[:,0]
pl=np.load(out/'planes1.0.npy')
good=(((shared[:,:,None]-pl[:,0])*pl[:,1]).sum(-1).min((1,2))>0)

for i,k in enumerate(range(605,1201,10)):
 if k%20!=15 or not good[i//2]:continue
 keep.append(i//2)
 x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
 s=setup(x,v,u(k));s.history=model.initial_history(x[None])
 g=at(s,native(shared[i//2]))
 assert g.isfinite().all()
 def up(y):
  a=y[inv]
  return torch.stack((a[...,0],-a[...,2],a[...,1]),-1)
 y=s.body_contact
 planes.append(torch.stack([up(y.collision_points),up(y.collision_normals)]))
 for j in range(16):
  assert g.isfinite().all(),(k,j)
  xyz.append(up(s.candidate))
  if j==15:break
  dx,his=w.network_update(w.network_inputs(s,s.candidate))
  raw.append(up(dx[0]))
  w.accept(s,w.evaluate_update(s,u(k),dx,his,compute_energy=False))
  g=grad(s)
arr=torch.stack(xyz).cpu().numpy().reshape(len(keep),16,-1,3)
assert np.array_equal(arr[:,0],shared[keep])
np.savez(out/f'match{factor}.npz',x=arr,raw=torch.stack(raw).cpu().numpy().reshape(len(keep),15,-1,3),keep=keep)
