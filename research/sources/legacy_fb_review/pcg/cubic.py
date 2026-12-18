from pathlib import Path
import sys,os,inspect,textwrap
dest=Path(__file__).resolve().parent
src=dest.parents[1]/'contact3/official_spin_audit/balance'
sys.path.insert(0,str(src))
from paired import A,torch,np,setup,at,grad,measure,native,base,compare,u,w,net,FusedOptimizer,m,device
import csv
def make_pcg(budget):
 assert budget in (8,100)
 cls=A.Krylov
 subclass=type('KrylovLimited',(cls,),{})
 if budget==8:
  code=textwrap.dedent(inspect.getsource(cls.solve))
  assert code.count('range(10)')==2
  code=code.replace('range(10)','range(8)').replace('repeat=9','repeat=0').replace('repeat=10','repeat=1')
  context={}
  exec(code,vars(A),context)
  subclass.solve=context['solve']
 return subclass(A.cap)
def run(budget,cap):
 q=native(np.load(base/'rollout/PCG5x8_settled.npz')['q'])
 init=native(np.load(compare/'pcg.npz')['initial'])
 solver=make_pcg(budget)
 name=f'cubic_{budget}'+('' if cap else '_nocap')
 with (dest/(name+'.csv')).open('w') as f:
  wr=csv.writer(f);wr.writerow('frame outer rms_N net_N abs_torque_Nm lin cap_halves halves ok max_dx_m'.split())
  for i,k in enumerate(range(605,1201,10)):
   x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
   s=setup(x,v,u(k))
   g=at(s,init[i].clone())
   def rec(j,lin=0,start=0,t=0,ok=True,size=0):
    vals=measure(g,s.candidate)
    row=[vals[key] for key in ('rms_N','net_N','abs_torque_Nm')]
    assert np.isfinite(row).all()
    wr.writerow([k,j,*row,float(lin),start,t,int(ok),size])
   rec(0)
   for j in range(1,16):
    sys0=A.system(s)
    assert len(sys0[3])<=A.cap
    dx=solver.solve(sys0,g)
    slope=(dx*g).sum()
    lin=(solver.mv(dx)+g).norm()/g.norm().clamp_min(1.e-30)
    base0=s.candidate;snap=s.collision_snapshot
    size=float(A.norm(dx).max())
    start=max(0,int(np.ceil(np.log2(max(1.,size/.002))))) if cap else 0
    passed=False
    for t in range(start,start+12):
     s.collision_snapshot=snap;s.candidate=base0
     s.candidate=w._truncate(s,base0+dx*(.5**t));g1=grad(s)
     if (g1*dx).sum()<=-.5*slope:
      passed=True;break
    g=g1
    if j==15:
     refreshed=at(s,s.candidate)
     assert (refreshed-g).double().norm()/len(g)**.5<1e-5
     g=refreshed
    rec(j,lin,start,t,passed,size)
   if i%10==0:print(name,k,flush=True)
   f.flush()
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream):
 for k in sys.argv[1:]:run(abs(int(k)),int(k)>0)
