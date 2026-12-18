"""Fit only the fixed outer's dynamics residual, with end-to-end trial evaluation."""
import json
import torch
from pd_load_probe import fb, out, view, pause_if_requested


def fit(frame,state,owner,op,line,restore,x0):
    restore()
    net=state.net
    n=state.n
    params=list(net.parameters())
    history=fb.History(*(t.clone() for t in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
    feat=-state.force().clone()
    xy=x0[:n,:2].double()
    mass=state.local.mass[owner][:,0].double()
    inertia=(mass*xy.square().sum(1)).sum()
    solver=torch.optim.LBFGS(params,lr=1.,max_iter=1,history_size=12,line_search_fn='strong_wolfe',
                             tolerance_grad=1e-9,tolerance_change=1e-10)
    def evaluate(backward):
        pause_if_requested(torch.cuda.synchronize)
        restore()
        state.step(False)
        if not bool(state.result[0]) or bool(view(owner.integration.status)[0,2]):
            raise RuntimeError('Invalid native trial')
        _,full,dyn,_,_,r=state.local.score(state,state.force())
        value=float(dyn)
        correction=op.x[:n].double()-x0[:n].double()
        force_rms=float(r.double().norm()/n**.5)
        alpha=float(line.stats[0,0])
        yaw=(mass*(xy[:,0]*correction[:,1]-xy[:,1]*correction[:,0])).sum()/inertia
        row=dict(dynamics=value,force_rms=force_rms,rms_mm=float(correction.norm()/n**.5)*1000,
                 yaw_deg=float(yaw.rad2deg()),alpha=alpha)
        if backward:
            full=full[0].clone()
            rhs=op.rhs[:n].clone()
            op.rhs[:n].zero_()
            _,soc,*_=state.local.score(state,state.force())
            seed=alpha*(full-soc[0])
            op.rhs[:n].copy_(rhs)
            with torch.enable_grad():
                d,_,leaves=fb.sample_step(net,feat,history,state.mask,state.graph)
                grad=torch.autograd.grad(d,leaves,seed[None])
            for p,g in zip(params,grad):
                p.grad=g[0].contiguous()
        return row
    initial_weights=[p.detach().clone() for p in params]
    trajectory=[evaluate(False)]
    def closure():
        with torch.no_grad():
            return evaluate(True)['dynamics']
    # Every row is the same physical trial, following a parameter update only.
    for i in range(128):
        solver.step(closure)
        row=evaluate(False)
        trajectory.append(row)
        if i%16==15:print(i+1,row,flush=True)
        if len(trajectory)>9 and abs(trajectory[-9]['dynamics']-row['dynamics'])<1e-4:
            break
    result=dict(frame=frame,outer=15,parameter_optimizer='L-BFGS on fixed input',trajectory=trajectory)
    # Test whether a stalled quasi-Newton search hid an accessible reduction.
    for p,initial in zip(params,initial_weights):
        p.copy_(initial)
    adam=torch.optim.Adam(params,lr=1e-4)
    adam_trace=[]
    for i in range(129):
        adam_trace.append(evaluate(True))
        if i<128:
            adam.step()
    result['adam_lr']=1e-4
    result['adam_trajectory']=adam_trace
    (out/f'finite_motion_{frame}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('initial and final',trajectory[0],trajectory[-1],flush=True)
