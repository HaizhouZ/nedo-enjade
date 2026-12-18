from pathlib import Path
import torch,sys,csv
from nedo.nn.network import MeshGraph
from nedo.state import History
from learned_rms import LearnedOptimizer,prepare_edges,radial
torch.set_grad_enabled(False)
torch.set_num_threads(6)
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
src=Path('../nedo-fb-physical-time-500k/run/rotation/sensitivity/matched')
geo=load(src/'mesh.pt')
n=len(geo['mass']);edge=geo['edges']
graph=MeshGraph.build(torch.cat((edge,edge.flip(0)),dim=1),n)
prepare_edges(graph)
models={}
for name in ('linear','radial','soft8','poolonly'):
 net=LearnedOptimizer().eval()
 net.load_state_dict(load(name+'/short/weights_001200.pt')['network'])
 models[name]=net
initial=[load(name+'/short/initial.pt')['network'] for name in models]
assert all(torch.equal(v,b[k]) for k,v in initial[0].items() for b in initial[1:])
rows=[]
for p in sorted(src.glob('state*.pt')):
 frame,j=map(int,p.stem[5:].split('_'))
 if not (605<=frame<=1095 and frame%10==5 and j in (1,5,15)):continue
 s=load(p);raw=-s['b'][None]
 high=raw.norm(dim=-1).topk(n//100).indices[0]
 for name,net in models.items():
  def features(m):
   hist=History(s['last'][None]*m,s['dx'][None],s['logs'][None])
   return net.features(raw*m,hist,graph)
  h=features(1); h2=features(2)
  cos=torch.nn.functional.cosine_similarity(h.double(),radial(h).double(),dim=-1,eps=1e-20)
  assert (cos[h.norm(dim=-1)>1e-12]-1).abs().max()<1e-10
  for compress in [name]:
   def head(x):
    u,l,a=net.readout(x,compress)
    d=u.tanh()*((s['logs'][None]+2*l.tanh()-1).clamp_min(-20)).exp()
    return d,u,l,a
   d,u,l,a=head(h)
   d2,_,_,_=head(h2)
   sat=(1-u.tanh().square()<.02)
   def delta(d,d2):return float(100*(d2-d).norm()/d.norm().clamp_min(1e-20))
   rows.append(dict(frame=frame,j=j,weights=name,compress=compress,sat_pct=float(sat.float().mean()*100),
                    high_pct=float(sat[0,high].float().mean()*100),scale_pct=float((1-l.tanh().square()<.02).float().mean()*100),
                    double_pct=delta(d,d2),high_double_pct=delta(d[0,high],d2[0,high]),
                    peak_attention_pct=float(a.max()*100)))
assert len(rows)==600
with open('probe_native.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
