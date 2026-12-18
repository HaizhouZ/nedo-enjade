from check import *
import json
models=json.load(open('eval_120000/models.json'))
model=LearnedOptimizer().double().eval()
def tangent(f,n): return f-dot(f,n)[:,None]*n
def sphere(i,w):return (((i>=13005)&(i<15567)&(w!=0)).any(1)&((i<13005)&(w!=0)).any(1))
def measure(dx):
 D=th.cat([dx,th.zeros_like(case.P[case.n:])])
 z=o[:,8:11].double()-(K@rel(D,i,w).unsqueeze(2)).squeeze(2)
 L=dot(z,n).relu()
 T=tangent(z,n)
 T=T*(mu*L/norm(T)).clamp_max(1)[:,None]
 slip=300*norm(tangent(rel(case.P+D-a['old'],i,w),n))
 point=rel(case.P+D,i,w*(i<13005))
 torque=cross(point,T)[:,2]
 return [v.item() for v in (L[m].sum(),norm(T[m]).sum(),torque[m].sum(),(ref[m]*slip[m]).sum()/ref[m].sum(),(L[m]*slip[m]).sum()/L[m].sum())]
for r in [1,5,15]:
 a=th.load(f'frame900-{r}.pt',map_location='cpu',weights_only=False)
 case=Replay(a);pre=a['pre'];o=pre['packet'];i=ids(o);w=o[:,4:8].double();n=pre['st'][:,4:7].double()
 mu=pre['data'][:,12].double()
 K=o[:,[11,12,13,12,14,15,13,15,16]].double().reshape(-1,3,3)
 m=sphere(i,w)
 ref=dot(o[:,8:11].double(),n).relu()
 print(r,'rows',m.sum().item(),'pre',measure(th.zeros_like(a['dx'][0])))
 for key,path in models.items():
  model.load_state_dict(th.load(path,map_location='cpu',weights_only=True)['network'])
  dx=case.step(model)
  vals=measure(dx.detach())
  ctx={}
  def collect(frame,event,arg):
   if frame.f_code==Replay.merit.__code__ and event=='return':ctx.update(frame.f_locals)
  sys.setprofile(collect)
  total=case.merit(dx)
  sys.setprofile(None)
  x,y=dot(ctx['delta'],ctx['t']),dot(ctx['delta'],ctx['b'])
  fr=(-(ctx['fu']*x+ctx['fv']*y+.5*(ctx['ku']*x*x+ctx['kv']*y*y))*ctx['episode'])[sphere(ctx['i'],ctx['w'])].sum()
  torque=[]
  for loss in (total,fr):
   grad=th.autograd.grad(loss,dx,retain_graph=True)[0]
   torque.append(float(cross(case.P[:case.n]+dx.detach(),-grad)[:,2].sum()))
  print(r,key,*['%.7g'%v for v in vals+torque])
