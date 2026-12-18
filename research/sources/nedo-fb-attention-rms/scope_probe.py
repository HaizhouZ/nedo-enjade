"""Measure effective attention support exactly without allocating N*N on the 50 shared trials."""
import argparse,csv,statistics
from pathlib import Path
import torch
from nedo.nn.network import MeshGraph, free_rms, feature_channels
from nedo.state import History

torch.set_num_threads(4)
torch.set_grad_enabled(False)
ap=argparse.ArgumentParser()
ap.add_argument('step',type=int)
args=ap.parse_args()
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
src=Path('../nedo-fb-physical-time-500k/run/rotation/sensitivity/matched')
geo=load(src/'mesh.pt')
n=len(geo['mass'])
edges=geo['edges']
graph=MeshGraph.build(torch.cat((edges,edges.flip(0)),dim=1),n)
pin=torch.zeros(n,dtype=torch.bool)
deg=(graph.row_ptr[1:]-graph.row_ptr[:-1])[:,None]
models={arm:load(Path(arm)/'run'/f'weights_{args.step:06d}.pt')['network'] for arm in ['attention','attention_ring']}
rows=[]
for path in sorted(src.glob('state*.pt')):
    frame,j=map(int,path.stem[5:].split('_'))
    if not (605<=frame<=1095 and frame%10==5 and j in (1,5,15)):continue
    s=load(path)
    raw=-s['b']
    G=free_rms(raw[None],pin)[0]
    hist=History(s['last'],s['dx'],s['logs'])
    x=feature_channels(raw,hist,pin[:,None],G,hist.log_scale.exp())
    for name,state in models.items():
        def linear(key):
            return torch.nn.functional.linear(x,state['normalizer.'+key+'.weight'],state['normalizer.'+key+'.bias'])
        q,k=torch.nn.functional.softplus(linear('qk')).chunk(2,dim=-1)
        w=linear('local').sigmoid() if name=='attention_ring' else torch.zeros_like(q[:,:1])
        # normalized attention weights are q @ k.T, after rescaling q by its row sum
        q=q/(q@k.sum(0)[:,None])
        # Per-query inverse Simpson effective count for the content branch.
        ss=((q@(k.T@k))*q).sum(1,keepdim=True)
        s_near=((k+deg*graph.neighbor_mean(k))*q).sum(1,keepdim=True)
        ss_mix=(1-w).square()*ss+(w.square()+2*w*(1-w)*s_near)/(deg+1)
        near=(1-w)*s_near+w
        if not any(z['arm']==name for z in rows):
            a=q[::127]@k.T
            assert (a.sum(1)-1).abs().amax()<2e-6
            torch.testing.assert_close(a.square().sum(1),ss[::127,0],rtol=5e-6,atol=1e-10)
            idx=torch.arange(n)[::127]
            for l,i in enumerate(idx):
                a[l]*=(1-w[i])
                a[l,i]+=w[i,0]/(deg[i,0]+1)
                a[l,graph.neighbors[graph.row_ptr[i]:graph.row_ptr[i+1]]]+=w[i,0]/(deg[i,0]+1)
            torch.testing.assert_close(a.square().sum(1),ss_mix[::127,0],rtol=5e-6,atol=1e-10)
        rows.append(dict(arm=name,frame=frame,j=j,n=n,content_effective=float((1/ss).median()),combined_effective=float((1/ss_mix).median()),near_mass=float(near.median()),gate_p10=float(w.quantile(.1)),gate_p50=float(w.median()),gate_p90=float(w.quantile(.9)),gate_std=float(w.std()),q_variation=float(((q-q.mean(0))@(k.T@k)*(q-q.mean(0))).sum(1).mean().clamp_min(0).sqrt()*n**.5)))
assert len(rows)==300
with open(f'support_{args.step}.csv','w') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
for arm in models:
    for j in (1,5,15):
        group=[r for r in rows if r['arm']==arm and r['j']==j]
        print(arm,j,{k:round(statistics.median(r[k] for r in group),5) for k in list(rows[0])[4:]})
