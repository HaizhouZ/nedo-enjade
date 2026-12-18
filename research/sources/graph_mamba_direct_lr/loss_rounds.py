"""No updates. Compare one-step loss, force balance and parameter gradients on matched states."""
import json
import trial_gradient as t
from fb import torch,gpu

def analyze(w,s,f,area,req,out):
    net=w.net
    params={i:torch.load(f'run/weights_{i:06d}.pt',map_location='cuda',weights_only=True)['network'] for i in (40000,50000)}
    net.load_state_dict(params[50000])
    w.prepare([0],[0])
    for _ in range(15):assert t.step(w)[0]['ok']
    assert w.commit([0])[0]
    s.can_continue=True
    t.advance_recorded_frame(s,s.check['frame']+1)
    assert s.recorded_upload.status.item()==0
    w.prepare([0],[])
    initial=t.snapshot(w,area,req)
    x0=w.force().clone()
    for policy in (40000,50000):
        initial()
        assert torch.equal(x0,w.force())
        gs=[]
        for j in range(1,16):
            pre=w.force().clone()
            op=w.local.contacts[w.owners[0]]
            prev=op.rhs[:w.n].square().sum(-1).mean().sqrt().item()
            restore=t.snapshot(w,area,req)
            rows={}
            for who in (0,90000-policy,policy):
                restore()
                assert torch.equal(pre,w.force())
                net.load_state_dict(params[who or policy])
                def override(m,args,out):
                    if who==0:return torch.zeros_like(out[0]),out[1]
                    if who==policy:inputs.append(args)
                inputs=[]
                handle=net.register_forward_hook(override)
                row,g=t.step(w)
                handle.remove()
                assert row['ok']
                rows[who]=row
            del restore
            args=inputs[0]
            with torch.enable_grad():
                pred,_=net(*args)
                assert torch.equal(pred,w.history.dx)
                sg=torch.autograd.grad(pred,w.params,g)
            vec=torch.cat([p.flatten() for p in sg])
            gs.append(vec)
            rec=dict(family=f,policy=policy,outer=j,frame=s.check['frame']+1,pre_force=prev,
                pre_schur=pre.square().sum(-1).mean().sqrt().item(),trials=rows,loss_decrease=rows[0]['q']-rows[policy]['q'],
                grad_dx=g.norm().item(),grad_theta=vec.norm().item(),cos_first=torch.nn.functional.cosine_similarity(vec,gs[0],dim=0).item())
            print(json.dumps(rec),file=out,flush=True)
        print(f,policy,'first-grad-norm share',float(gs[0].norm()/torch.stack(gs).norm(dim=1).sum()),'first/total',float(gs[0].norm()/torch.stack(gs).sum(0).norm()),'last',rows[policy]['force'],flush=True)
    net.load_state_dict(params[50000])

if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        t.run(50000, experiment=analyze,prefix='loss_rounds')
