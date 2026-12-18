"""VJPs of the production post-trial objective and vertical translation residual."""
import csv
import numpy as np
import torch
from pd_load_probe import out, clip, x, n, fb, pause_if_requested

def inspect(state,probe,body,saved,frames):
    o=probe.owner
    op=state.local.contacts[o]
    def score():
        return state.local.score(state,state.force())[1][0].clone()
    def cosine(a,b):
        return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30))
    with (out/'mode_grad.csv').open('w',buffering=1) as file:
        wr=csv.writer(file)
        wr.writerow('frame outer Fz_N rms_N vertical_fraction cos_dx cos_param soc_over_total_param raw_train_norm raw_vertical_norm alpha forward_max_error_um'.split())
        for k in frames:
            pause_if_requested(torch.cuda.synchronize)
            X=np.concatenate([saved[k-2],body[k-1]])
            Y=np.concatenate([saved[k-3],body[k-2]])
            clip.state=X,(X-Y)*300,np.concatenate([x,body[k]])
            probe.prepare(k)
            state.prepare([0],[0])
            for j in range(1,16):
                h=fb.History(*(v.clone() for v in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
                grad=-state.force().clone()
                state.step(False)
                assert state.result[0]
                if j not in (1,5,10,11,12,13,14,15):continue
                original=op.rhs.clone()
                full=score()
                try:
                    op.rhs.zero_()
                    soc=score()
                    op.rhs[:n,2].fill_(original[:n,2].sum()/n)
                    vertical=score()-soc
                finally:
                    op.rhs.copy_(original)
                alpha=state.search.stats[0,0].clone()
                with torch.enable_grad():
                    dx,_,params=fb.sample_step(state.net,grad,h,state.mask,state.graph)
                    def back(v):
                        grads=torch.autograd.grad(dx,params,grad_outputs=(alpha*v)[None].float(),retain_graph=True)
                        return torch.cat([t.flatten() for t in grads]).double()
                    f,z,c=back(full),back(vertical),back(soc)
                err=float((dx[0]*alpha-op.z[:n]).abs().max())*1e6
                assert err<0.2,(k,j,err)
                total=original[:n].double()
                wr.writerow([k,j,float(total[:,2].sum()),float(total.norm()/n**.5),
                    float(total[:,2].sum().square()/(n*total.square().sum())),cosine(full.double(),vertical.double()),
                    cosine(f,z),float(c.norm()/f.norm()),float(f.norm()),float(z.norm()),float(alpha),err])
            print('gradient',k,flush=True)
