"""CPU replay. Hold global RMS constant while changing the contact part of the observation."""
import csv, sys, statistics, torch
from pathlib import Path
from learned_rms import LearnedOptimizer
from nedo.nn.network import MeshGraph, free_rms, feature_channels
from nedo.state import History
torch.set_num_threads(6)
torch.set_grad_enabled(False)
root=Path(__file__).resolve().parents[1]
old=root.parent/'nedo-fb-physical-time-500k'
states=old/'run/rotation/sensitivity/matched'
load=lambda p:torch.load(p,map_location="cpu",weights_only=True)
geom=load(states/'mesh.pt')
n=len(geom['mass'])
e=geom['edges']
graph=MeshGraph.build(torch.unique(torch.cat([e.T,e.flip(0).T]),dim=0).T.contiguous(),n)
mask=torch.zeros(n,dtype=torch.bool)
deg=(graph.row_ptr[1:]-graph.row_ptr[:-1]).view(-1,1)
def L(b):
 q=b.square().mean(1,keepdim=True)
 return (q+deg*graph.neighbor_mean(q))/(1+deg)
def predict(net,b,h,den):
 f=feature_channels(-b,h,mask[:,None],den,h.log_scale.exp())
 latent,u=net.encode(f,graph)
 scale=(h.log_scale+net.scale_controller(latent.mean(0,keepdim=True))).clamp_min(-20).exp()
 return u,scale
step=int(sys.argv[1]) if len(sys.argv)>1 else 50000
def model(path):
 net=LearnedOptimizer().eval()
 p=load(path/'run'/f'weights_{step:06d}.pt')['network']
 w=float(p['local_logit'].sigmoid()) if 'local_logit' in p else 0.
 net.load_state_dict({'local_logit':torch.zeros(1),**p})
 return net,w
nets={'global':model(old),'mixed':model(root)}
print({k:v[1] for k,v in nets.items()})
rows=[]
for path in sorted(states.glob('state*.pt')):
 k,j=map(int,path.stem[5:].split('_'))
 if not (605<=k<=1095 and k%10==5):continue
 s=load(path);h=History(s['last'],s['dx'],s['logs'])
 a=s['50'];b=s['100']
 # Exclude even one-ULP differences, then exclude the two-ring influence of L and the GNN.
 near=(a!=b).any(-1,keepdim=True)
 changed=near.float().mean().item()
 for i in range(2):near=near|(graph.neighbor_mean(near.float())>0)
 far=~near[:,0]
 if not far.any():continue
 G0=free_rms(a[None],mask).square().view(1)
 G1=free_rms(b[None],mask).square().view(1)
 l0,l1=L(a),L(b)
 for label,(net,w) in nets.items():
  v0,s0=predict(net,a,h,((1-w)*G0+w*l0).sqrt())
  v1,s1=predict(net,b,h,((1-w)*G1+w*l1).sqrt())
  vc,sc=predict(net,b,h,((1-w)*G0+w*l1).sqrt())
  assert torch.equal(v0[far],vc[far])
  ref=(v0[far]*s0)
  def diff(out):return float((out-ref).norm()/ref.norm())*100
  rows.append(dict(k=k,j=j,net=label,changed=changed,far=float(far.float().mean()),full=diff(v1[far]*s1),pool_only=diff(vc[far]*sc),fixed_scale=diff(v1[far]*s0),scale_only=diff(v0[far]*s1)))
with (root/f'pool_{step}.csv').open('w') as fp:
 writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for label in nets:
 for j in [1,5,15]:
  t=[r for r in rows if r['net']==label and r['j']==j]
  print(label,j,len(t),{k:round(statistics.median(v[k] for v in t),6) for k in list(rows[0])[3:]})
