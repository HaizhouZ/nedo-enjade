from library import *
import json,sys,numpy as np,csv
from pathlib import Path
torch.set_grad_enabled(False)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
e=torch.tensor(np.load('edges.npy'),device='cuda');i,j=torch.cat([e,e.flip(0)],1)
d=torch.bincount(i,minlength=13005);t=i.argsort()
A=torch.sparse_csr_tensor(torch.cat([i.new_zeros(1),d.cumsum(0)]),j[t],d[i[t]].float().reciprocal(),size=(13005,13005))
def P(x):
 return (A@x.transpose(0,1).reshape(13005,-1)).reshape(13005,-1,3).transpose(0,1)
def lag(x):return torch.cat([torch.zeros_like(x[:1]),x[:-1]])
stage=sys.argv[1]
for tag in ('fb','prox'):
 models=json.loads(Path('models/'+tag+'.json').read_text())
 from clock import logscale
 if stage!='val':
  second=json.loads(Path('models/'+tag+'_second.json').read_text())
  if stage=='refine':models=second
  else:models.update(second)
 if stage=='test':models={k:models[k] for k in json.loads(Path('selection.json').read_text())[tag]}
 frames=range(645,1201,60) if stage!='test' else range(615,1201,20)
 with open(f'{stage}_{tag}_fit.csv','w') as out:
  wr=csv.writer(out);wr.writerow('name frame j score cosine relnorm'.split())
  for k in frames:
   r,x=torch.from_numpy(np.load(f'cache/{tag}_{k}.npy')).cuda().unbind(1)
   p=lag(r);s=lag(x)
   for start in range(0,200,40):
    sl=slice(start,start+40)
    f=inputs(r[sl],p[sl],s[sl],P);y=x[sl]
    for name,spec in models.items():
     coef=torch.tensor(spec['weight'],device='cuda')[spec['phase'][sl]]
     v=sum(f[key]*coef[:,None,:,i] for i,key in enumerate(spec['terms']))
     L=torch.tensor(spec['scale'][sl],device='cuda',dtype=torch.float32)[:,None]
     L+=spec['beta']*(rms(r[sl]).log()-torch.tensor(spec['ref'][sl],device='cuda')[:,None])
     if 'controller' in spec:
      B=spec.get('blend',1.)
      L=(1.-B)*L+B*logscale(r[sl],p[sl],s[sl],torch.tensor(spec['controller'],device='cuda'))[:,None]
     q=v*L.exp()
     score=1-(rms(q-y)/rms(y)).square()
     cosine=(q*y).mean((1,2),keepdim=True)/(rms(q)*rms(y))
     vals=torch.cat([score,cosine,rms(q)/rms(y)],2).squeeze(1).cpu().tolist()
     for idx,row in enumerate(vals):wr.writerow([name,k,start+idx+1,*row])
 print(stage,tag,'complete',flush=True)
