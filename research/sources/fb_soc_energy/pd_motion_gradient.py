"""How the gradient of the dynamics loss changes the cloth displacement at one outer."""
import json
import torch
from pd_load_probe import fb, out, pause_if_requested, view


def compare(frame, state, owner, op, line, restore, x0):
    restore()
    n = state.n
    net = state.net
    feat = -state.force().clone()
    hist = fb.History(*(t.clone() for t in (state.hist.last_gradient, state.hist.last_update, state.hist.log_scale)))
    with torch.enable_grad():
        predicted, _, leaves = fb.sample_step(net, feat, hist, state.mask, state.graph)
    def vjp(seed):
        return torch.autograd.grad(predicted, leaves, seed[None].float(), retain_graph=True)
    pos = x0[:n].double()
    mass = state.local.mass[owner][:,0].double()
    mass = mass/mass.sum()
    planar = pos.clone()
    planar[:,2] = 0
    arm = torch.stack((-pos[:,1],pos[:,0],pos[:,2]*0),dim=1)
    yaw = (180/torch.pi)*mass[:,None]*arm/(mass*arm.square().sum(1)).sum()
    radial = 1e6*mass[:,None]*planar/planar.norm(dim=1,keepdim=True).clamp_min(1e-12)
    up = torch.zeros_like(radial)
    up[:,2] = 1e6*mass
    modes = dict(yaw_deg=yaw, radial_um=radial, up_um=up)
    def replay():
        pause_if_requested(torch.cuda.synchronize)
        restore()
        state.step(False)
        assert bool(state.result[0]) and not view(owner.integration.status)[0,2] and float(line.stats[0,0])==1.
        _, grad, dyn, _, _, _ = state.local.score(state,state.force())
        return op.x[:n].double()-pos, float(dyn), grad[0].clone()
    def moments(value):
        return {name:float((weight*value).sum()) for name,weight in modes.items()}
    base, loss0, total_g = replay()
    assert (base-predicted[0]).abs().max()<7e-8
    rhs = op.rhs[:n].clone()
    op.rhs[:n].zero_()
    _, fb_g, _, _, _, _ = state.local.score(state,state.force())
    dyn_g = total_g-fb_g[0]
    op.rhs[:n].copy_(rhs)
    gradients = vjp(dyn_g)
    observations = {name:vjp(value) for name,value in modes.items()}
    params = list(net.named_parameters())
    def dot(a,b):
        return float((a.double()*b.double()).sum())
    result = dict(frame=frame,outer=15,baseline=dict(**moments(base),dynamics_loss=loss0),gradient={})
    for group in ('direction_head','scale_head','trunk','all'):
        def belongs(name):
            head = name.split('.')[0]
            return group=='all' or group==head or (group=='trunk' and head not in ('direction_head','scale_head'))
        indices=[i for i,(name,p) in enumerate(params) if belongs(name)]
        gsq=sum(dot(gradients[i],gradients[i]) for i in indices)
        rec={'squared_gradient_norm':gsq,'derivative_per_unit_loss_decrease':{},'checks':{}}
        for name,obs in observations.items():
            rec['derivative_per_unit_loss_decrease'][name]=-sum(dot(gradients[i],obs[i]) for i in indices)/gsq
        for h in (.25,1.):
            results=[]
            starts=[params[i][1].clone() for i in indices]
            try:
                for sign in (-1,1):
                    for i,base_param in zip(indices,starts):
                        params[i][1].copy_(base_param+sign*h/gsq*gradients[i][0])
                    displacement,l,_=replay()
                    results.append(dict(**moments(displacement-base),dynamics_loss=l))
            finally:
                for i,base_param in zip(indices,starts):params[i][1].copy_(base_param)
            rec['checks'][h]=dict(descent=results[0],ascent=results[1])
        result['gradient'][group]=rec
    d,l,_=replay()
    result['repeat_error']=dict(**moments(d-base),loss=l-loss0)
    (out/f'motion_gradient_{frame}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result),flush=True)
