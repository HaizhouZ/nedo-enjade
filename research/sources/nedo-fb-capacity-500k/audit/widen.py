"""Duplicate every hidden unit of the width-64 network, sharing its outgoing weight equally."""
import csv,torch
from check import root,model,LearnedOptimizer,SymmetricTritonGraph,History,rel
@torch.no_grad()
def run():
    source=model('w64d1').eval()
    wide=LearnedOptimizer(width=128,depth=1).cuda().eval()
    for name,x in source.state_dict().items():
        y=wide.state_dict()[name]
        repeats=[t//s for s,t in zip(x.shape,y.shape)]
        assert all(v in [1,2] for v in repeats)
        y.copy_(x.repeat(*repeats)/(repeats[1] if x.ndim==2 else 1))
    rows=[]
    for name in ['w64d1','w96d1','w128d1','w96d2','w128d2']:
        z=torch.load(root/name/'sample.pt',map_location='cuda',weights_only=True)
        graph=SymmetricTritonGraph(z['neighbors'],z['row_ptr'])
        for i in range(len(z['keys'])):
            if not z['keys'][i,1]:break
            g,og,u,_,_=z['vecs'][i]
            h=History(og[None],u[None],z['keys'][i,11:14].view(1,1,3))
            def test(net):return net(gradient=g[None],history=h,pinned=z['mask'],graph=graph)
            a,h1=test(source);b,h2=test(wide)
            rows.append(dict(input_from=name,index=i,relative_output=rel(b,a),max_log_scale_diff=float((h2.log_scale-h1.log_scale).abs().max())))
    print(len(rows),max(r['relative_output'] for r in rows),max(r['max_log_scale_diff'] for r in rows))
    with (root/'widen.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
run()
