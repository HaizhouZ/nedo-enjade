"""Counterfactual single-correction tests, holding RMS, controller weights and inputs fixed."""
import torch,csv,statistics,sys
from pathlib import Path
from learned_rms import LearnedOptimizer,spatial_message
from nedo.nn.network import MeshGraph,feature_channels
from nedo.state import History
torch.set_num_threads(6)
torch.set_grad_enabled(False)
step=int(sys.argv[1])
def load(p):return torch.load(p,weights_only=True,map_location='cpu')
src=Path('../nedo-fb-physical-time-500k/run/rotation/sensitivity/matched')
geo=load(src/'mesh.pt')
n=len(geo['mass'])
edges=geo['edges']
graph=MeshGraph.build(torch.cat((edges,edges.flip(0)),dim=1),n)
pin=torch.zeros(n,dtype=torch.bool)
net=LearnedOptimizer().eval()
net.load_state_dict(load(f'global_message/run/weights_{step:06d}.pt')['network'])
blk=net.blocks[0]
zero=net.global_out(net.value_proj(blk.norm1(net.input_encoder(torch.zeros(1,9)))))
rows=[]
def rel(x,ref):return float((x-ref).norm()/ref.norm().clamp_min(1e-30)*100)
for file in sorted(src.glob('state*.pt')):
 frame,j=map(int,file.stem[5:].split('_'))
 if not (605<=frame<=1095 and frame%10==5 and j in (1,5,15)):continue
 s=load(file)
 raw=-s['b'][None]
 hist=History(*(s[k][None] for k in ['last','dx','logs']))
 mask=pin[None,:,None]
 scale=hist.log_scale.exp()
 rms,q,k,den=net.normalizer(raw,hist,mask,pin,graph,scale)
 x=feature_channels(raw,hist,mask,rms,scale)
 h=net.input_encoder(x[0])
 z=blk.norm1(h)
 loc=blk.projection(graph.neighbor_mean(z))
 val=net.value_proj(z)[None]
 msg=net.global_out(spatial_message(q,k,val,den)[0])
 avg=msg.mean(0,keepdim=True)
 def run(m):
  t=h+loc+m
  u=net.output_norm(t+blk.mlp(blk.norm2(t)))
  direction=net.direction_head(u).tanh()
  scales=(hist.log_scale[0]+net.scale_controller(u.mean(0,keepdim=True))).clamp_min(-20).exp()
  return direction*scales,direction,scales
 d0,u0,s0=run(msg)
 if frame==605:
  gold,_=net(gradient=raw,history=hist,pinned=pin,graph=graph)
  torch.testing.assert_close(d0,gold[0])
 for label,m in [('mean_only',avg),('demeaned',msg-avg),('off',0.),('uniform_V',net.global_out(val.mean(1))),('zero_input_bias',zero)]:
  d,u,sc=run(m)
  rows.append(dict(step=step,frame=frame,j=j,mode=label,dx_pct=rel(d,d0),direction_head_pct=rel(u,u0),scale_head_pct=rel(sc,s0),unit_change_pct=rel(d/d.norm(),d0/d0.norm()),nonuniform_pct=rel(avg.expand_as(msg),msg),message_over_local_pct=float(msg.norm()/loc.norm()*100)))
assert len(rows)==750
with open(f'message_effect_{step}.csv','w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for label in dict.fromkeys(r['mode'] for r in rows):
 print(label, {key:round(statistics.median(v[key] for v in rows if v['mode']==label),3) for key in list(rows[0])[4:]},flush=True)
