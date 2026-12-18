"""Read-only output effect of tying normalized queries, uniform weights, or tying local gates."""
from pathlib import Path
exec(Path("scope_probe.py").read_text().split("rows=[]")[0])
from nedo.nn.network import LearnedOptimizer
nets={}
for name,state in models.items():
    net=LearnedOptimizer().eval()
    net.load_state_dict({k:v for k,v in state.items() if not k.startswith('normalizer.')})
    nets[name]=net
rows=[]
for path in sorted(src.glob('state*.pt')):
    frame,j=map(int,path.stem[5:].split('_'))
    if not (605<=frame<=1095 and frame%10==5 and j in (1,5,15)):continue
    s=load(path)
    raw=-s['b']
    G=free_rms(raw[None],pin)[0]
    hist=History(s['last'],s['dx'],s['logs'])
    x=feature_channels(raw,hist,pin[:,None],G,hist.log_scale.exp())
    v=(raw/G).square().mean(-1,keepdim=True)
    ring=(v+deg*graph.neighbor_mean(v))/(1+deg)
    for name,state in models.items():
        net=nets[name]
        def linear(key):
            return torch.nn.functional.linear(x,state['normalizer.'+key+'.weight'],state['normalizer.'+key+'.bias'])
        q,k=torch.nn.functional.softplus(linear('qk')).chunk(2,dim=-1)
        w=linear('local').sigmoid() if name=='attention_ring' else torch.zeros_like(q[:,:1])
        a=(q@(k.T@v))/(q@k.sum(0)[:,None])
        # mean of the attention-weighted mean squares is exactly the average attention row applied to v
        def predict(z,t):
            den=G*((1-t)*z+t*ring).sqrt()
            f=feature_channels(raw,hist,pin[:,None],den,hist.log_scale.exp())
            latent,u=net.encode(f,graph)
            step=(hist.log_scale+net.scale_controller(latent.mean(0,keepdim=True))).clamp_min(-20).exp()
            return u*step,den
        d0,r0=predict(a,w)
        tags={'shared_query':(a.mean(),w),'uniform':(v.mean(),w)}
        if name=='attention_ring':tags['shared_gate']=(a,w.mean())
        for tag,(val,gate) in tags.items():
            d,r=predict(val,gate)
            rows.append(dict(arm=name,frame=frame,j=j,test=tag,
                dx_pct=float(100*(d-d0).norm()/d0.norm()),rms_pct=float(100*(r-r0).norm()/r0.norm())))
with open(f'effect_{args.step}.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for nm in nets:
 for tag in tags:
    t=[r for r in rows if r['arm']==nm and r['test']==tag]
    if t:print(nm,tag,len(t),[(j,round(statistics.median(v['dx_pct'] for v in t if v['j']==j),4)) for j in [1,5,15]])
