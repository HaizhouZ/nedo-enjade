from pathlib import Path
import json,torch
weights=json.loads(Path(__file__).with_name('weights.json').read_text())
def rollout(alg,st,r,b,j,step):
 model,name=alg.split('/')
 a=weights[model][name]
 s=st.hist.last_update[0]
 P=st.graph.neighbor_mean
 if name=='BlockHB':return a[0]*b+a[1]*s
 if name=='graphJac':return a[0]*j+a[1]*P(j)+a[2]*s+a[3]*P(s)
 def rms(x):return x.square().mean().clamp_min(1e-35).sqrt()
 g=rms(r)
 if step==1:return a[0]*(r/g)
 u=rms(s)
 if name=='adaptiveGraph':
  y=r/(r.norm(dim=1,keepdim=True)+g)*u
  return a[1]*y+a[2]*P(y)+a[3]*s+a[4]*P(s)
 assert name=='adaptiveClip'
 v=u*torch.tanh(r/g)
 w=u*torch.tanh(-st.hist.last_gradient[0]/g)
 t=u*torch.tanh(s/u)
 return a[1]*v+a[2]*w+a[3]*t+a[4]*P(v)+a[5]*P(w)+a[6]*P(t)
