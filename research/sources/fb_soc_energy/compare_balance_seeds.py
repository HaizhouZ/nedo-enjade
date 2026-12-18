"""Compare two dynamics-only backward seeds on the same FB checkpoint and trial."""
import json
import torch
import pd_gradient_path
from pd_matched_trial import evaluate
from pd_load_probe import fb, gpu, out, pause_if_requested

def compare(frame,state,owner,op,restore):
    restore()
    feat=-state.force().clone()
    h=fb.History(*(x.clone() for x in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
    with torch.enable_grad():
        dx,_,leaves=fb.sample_step(state.net,feat,h,state.mask,state.graph)
    pause_if_requested(torch.cuda.synchronize)
    state.step(False)
    assert state.result[0]
    torch.testing.assert_close(dx[0],op.z[:state.n],rtol=2e-3,atol=2e-9)
    _,total,_,_,_,r=state.local.score(state,state.force())
    direct=r.clone()
    total=total.clone()
    saved=op.rhs[:state.n].clone()
    try:
        op.rhs[:state.n].zero_()
        soc=state.local.score(state,state.force())[1].clone()
    finally:
        op.rhs[:state.n].copy_(saved)
    square=total-soc
    def angle(x,y):
        x,y=x.flatten().double(),y.flatten().double()
        c=torch.nn.functional.cosine_similarity(x,y,dim=0).clamp(-1,1)
        return dict(cos=float(c),degrees=float(torch.rad2deg(torch.acos(c))))
    def vjp(seed):
        return torch.cat([g.flatten() for g in torch.autograd.grad(dx,leaves,seed,retain_graph=True)])
    report=dict(frame=frame,outer=15,displacement_seed=angle(direct,square),params=angle(vjp(direct),vjp(square)))
    (out/f'dynamics_seeds_{frame}.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report,flush=True)
if __name__=='__main__':
    pd_gradient_path.diagnose=compare
    stream=torch.cuda.Stream()
    with torch.no_grad(),torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
        evaluate(995,gradient_probe=True)
