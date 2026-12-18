"""Upstream networks on the same initial trial and motion as the AL sweep."""
from pathlib import Path
import sys
out=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(out.parent/'contact3/official_spin_audit/balance'))
from run import *
def replay():
 q=native(np.load(out/'rollout/PCG5x8_settled.npz')['q'])
 refdata=np.load(compare/'pcg.npz')
 init=native(refdata['initial'])
 for model in ['05','08']:
  network=net(model)
  fn=FusedOptimizer(network,w.graph,len(m.rest))
  with (out/'eval/legacy60'/f'official{model}_50.csv').open('w') as f:
   wr=csv.writer(f);wr.writerow(['frame','outer','rms_N'])
   for i in range(60):
    k=int(refdata['frames'][i])
    assert k==605+10*i
    x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
    s=setup(x,v,u(k));s.history=network.initial_history(x[None])
    g=at(s,init[i].clone())
    for j in range(51):
     r=rms(g).item()
     assert np.isfinite(r)
     wr.writerow([k,j,r])
     if j==50:break
     dx,his=fn(gradient=g[None],history=s.history,pinned=m.pinned,graph=w.graph)
     w.accept(s,w.evaluate_update(s,u(k),dx,his,compute_energy=False))
     g=grad(s)
  print(model,'done',flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):replay()
