from probe import *
from nedo.nn.network import node_features
@torch.no_grad()
def audit():
    sm,s,w=start();v=s.probe.clip.velocity_rate
    refs={n:network() for n in ['run_200000','run_250000','inward_154200','run_150000']}
    for n,m in refs.items():m.load_state_dict(ck(n))
    out=[]
    for n,rate in [('run_250000',v),('inward_154200',v),('inward_154200',1.),('run_200000',v)]:
        w.net.load_state_dict(ck(n))
        def inspect(net,inputs,kw,res):
            h=kw['history'];g=kw['gradient']
            prev=norm(h.last_gradient);cur=norm(g)
            ratios=[.1,.25,.5,1.,2.,4.,10.]
            def test(pg,up,model=net):
                z=History(pg,up,h.log_scale)
                feat,_=node_features(gradient=g,history=z,pinned=w.mask)
                hidden,_=model.encode(feat[0],w.graph)
                return arr(model.scale_controller(hidden.mean(0)).exp())
            def gscan(r):return test(h.last_gradient*float(r*cur/prev),h.last_update)
            values={str(x):gscan(x) for x in ratios} if prev>0 else {}
            current=test(h.last_gradient,h.last_update)
            assert max(abs(a-b) for a,b in zip(current,arr((res[1].log_scale-h.log_scale).exp())))<1e-4
            out.append(dict(name=n,rate=rate,f=s.check['frame'],k=1+sum(t['name']==n and t['rate']==rate and t['f']==s.check['frame'] for t in out),pre=cur,prev=prev,ratio=prev/cur,gain=current,gsweep=values,usweep={str(x):test(h.last_gradient,h.last_update*x) for x in ratios},refs={key:test(h.last_gradient,h.last_update,mod) for key,mod in refs.items()}))
        hook=w.net.register_forward_hook(inspect,with_kwargs=True)
        run(s,w,rate);hook.remove()
    save('features',out)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):audit()
