"""Paired fixed-state and fixed-frame comparisons, including a repeated control."""
import json
import os
import torch
from pathlib import Path
from pd_load_probe import out, pause_if_requested

def compare(k,state,probe,op,line,restore):
    step=int(os.environ.get('AB_STEP','500300'))
    models={'original':out/'weights_500000.pt',
            'control':Path(f'balance_ab_base/weights_{step:06d}.pt'),
            'balance':Path(f'balance_ab_net/weights_{step:06d}.pt'),
            'repeat':out/'weights_500000.pt'}
    weights={label:torch.load(path,map_location='cpu',weights_only=True)['network'] for label,path in models.items()}
    report={'frame':k,'step':step,'one':{},'rollout':{}}
    def metrics():
        force=op.rhs[:state.n].double()
        return dict(norm_N=float(force.norm()),net_N=float(force.sum(0).norm()),
                    net_z_N=float(force.sum(0)[2]))
    def advance():
        pause_if_requested(torch.cuda.synchronize)
        state.step(False)
        return bool(state.result[0])
    for label,w in weights.items():
        restore()
        state.net.load_state_dict(w)
        assert advance()
        report['one'][label]=metrics()
        if k==995 and label=='original':
            d=op.z[:state.n].clone()
            r=-op.rhs[:state.n].clone()
            backup=op.rhs[:state.n].clone()
            op.rhs[:state.n].copy_(-(r+r.sum(0)))
            g=state.local.score(state,state.force())[1][0].clone()
            op.rhs[:state.n].copy_(backup)
            fds=[]
            for h in [.05,.1]:
                values=[]
                for sign in [-1,1]:
                    restore()
                    def perturbed_step(full):
                        full=full.clone()
                        full[0,:state.n]=(1+sign*h)*d
                        return full
                    state.search=perturbed_step
                    assert advance()
                    _,_,local_energy,phi_n,phi_t,rr=state.local.score(state,state.force())
                    values.append(float(local_energy+phi_n+phi_t+.5*rr.double().sum(1).square().sum()))
                fds.append((values[1]-values[0])/(2*h))
            report['weighted_loss_gradient_check']=dict(analytic=float((d.double()*g.double()).sum()),finite_differences=fds)
    for label,w in weights.items():
        state.net.load_state_dict(w)
        probe.prepare(k)
        state.prepare([0],[0])
        state.search=line
        curve=[metrics()]
        for outer in range(15):
            if not advance():break
            curve.append(metrics())
        report['rollout'][label]=curve
    dest=out/f'balance_eval_{step}_{k}.json'
    dest.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(k,{label:(len(rows)-1,rows[0],rows[-1]) for label,rows in report['rollout'].items()},flush=True)
