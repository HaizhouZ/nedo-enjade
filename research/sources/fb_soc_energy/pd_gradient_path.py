"""Differentiate the single-step training loss through recovered contact and the two heads."""
import json
import torch
from pd_load_probe import fb, out, view, pause_if_requested

def diagnose(k,state,o,op,restore):
    net=state.net
    n=state.n
    feat=-state.force().clone()
    history=fb.History(*(x.clone() for x in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
    params=list(net.named_parameters())
    with torch.enable_grad():
        dx,_,leaves=fb.sample_step(net,feat,history,state.mask,state.graph)
    def vjp(g):
        return torch.autograd.grad(dx,leaves,g[None].float(),retain_graph=True)
    def group(name):
        return name.split('.')[0] if name.startswith(('scale_head.','direction_head.')) else 'trunk'
    def vector(v,which):
        return torch.cat([a.reshape(-1) for (name,_),a in zip(params,v) if group(name)==which]).double()
    def score():
        q,g,d,a,b,r=state.local.score(state,state.force())
        return float(q),g[0].clone(),r[0].clone(),float(a+b)
    def apply(custom=None):
        pause_if_requested(torch.cuda.synchronize)
        restore()
        if custom is not None:
            def proposal(full):
                step=torch.zeros_like(full)
                step[0,:n]=custom
                return step
            state.search=proposal
        state.step(False)
        assert bool(state.result[0]) and not view(o.integration.status)[0,2]
        return score()
    def adjoint(seed):
        saved=op.rhs[:n].clone()
        op.rhs[:n].copy_(-seed)
        _,g,_,_=score()
        op.rhs[:n].copy_(saved)
        return g
    def dot(a,b):
        return float((a.double()*b.double()).sum())
    def cos(a,b):
        return dot(a,b)/(float(a.double().norm())*float(b.double().norm())+1e-30)
    q,g,r,soc=apply()
    d=op.z[:n].clone()
    assert torch.allclose(dx.detach()[0],d,atol=2e-9,rtol=1e-3)
    gfb=adjoint(torch.zeros_like(r))
    shell=state.local.shell[o]
    seed=state.local.seed[o]
    seed[:n].copy_(r)
    gg=torch.zeros_like(op.x)
    shell.apply(op.x,seed,gg)
    bulk=gg[:n]+r*state.local.mass[o]/shell.dt.square()
    terms={'full':g,'bulk':bulk,'via_lambda':g-bulk-gfb,'soc_fb':gfb}
    z=torch.zeros_like(r);z[:,2]=1
    # For torque Tau = sum (x cross r)_z both its lever and its force vary.
    x=op.x[:n].clone()
    lever=torch.stack((-x[:,1],x[:,0],0*x[:,0]),dim=1)
    tau=dot(lever,r)
    vertical=adjoint(z*r[:,2].mean())-gfb
    torque=(adjoint(lever)-gfb+torch.stack((r[:,1],-r[:,0],0*r[:,0]),dim=1))*tau
    a=vjp(g); b=vjp(vertical); c=vjp(torque)
    results={'frame':k,'outer':15,'loss':q,'soc_fb_merit':soc,'step_um':float(d.double().norm()/n**.5)*1e6,
        'terms':{},'heads':{},'fd':{}}
    for name,t in terms.items():
        results['terms'][name]={'norm':float(t.double().norm()),'dot_d':dot(t,d),'up_one_um':dot(t,z)*1e-6,
            'dot_d_by_axis':(t.double()*d).sum(0).tolist(),'yaw_one_urad':dot(t,lever)*1e-6}
    for name in ['direction_head','scale_head','trunk']:
        v=vector(a,name)
        results['heads'][name]={'norm':float(v.norm()),'cos_vertical':cos(v,vector(b,name)),'cos_torque':cos(v,vector(c,name))}
    from pd_contact_gradient import components
    grouped=dict(components(op,r))
    results['recovery_split_error']=float((sum(grouped.values())-terms['via_lambda']).norm()/terms['via_lambda'].norm())
    assert results['recovery_split_error']<2e-5,results['recovery_split_error']
    results['recovery_contacts']={}
    for name,t in grouped.items():
        grads=vjp(t)
        results['recovery_contacts'][name]=dict(dot_d=dot(t,d),yaw_one_urad=dot(t,lever)*1e-6,
            up_one_um=dot(t,z)*1e-6,
            **{head:dot(vector(grads,head),vector(a,head))/dot(vector(a,head),vector(a,head)) for head in ('direction_head','scale_head')})
    for name,move,h in [('scale',d,.1),('scale_small',d,.05),('up_um',z*1e-6,.5),('yaw_urad',lever*1e-6,1.)]:
        plus=apply(d+h*move)[0]; minus=apply(d-h*move)[0]
        results['fd'][name]=dict(plus=plus,minus=minus,h=h,analytic=dot(g,move),measured=(plus-minus)/(2*h))
    q0,g0,_,_=apply(torch.zeros_like(d))
    results['at_zero']={'loss':q0,'dot_d':dot(g0,d),'cos_negative_grad_d':cos(-g0,d)}
    results['at_accepted_cos_negative_grad_d']=cos(-g,d)
    for which in ('direction_head','scale_head'):
        selected=[(p,p.clone(),grad[0].clone()) for (name,p),grad in zip(params,a) if group(name)==which]
        norm=results['heads'][which]['norm']
        for drop in (.25,1.0):
            h=drop/norm
            losses=[]
            physics=[]
            try:
                for sign in (-1,1):
                    for p,start,grad in selected:p.copy_(start+sign*h*grad/norm)
                    pred,_=fb.exact_step(net,feat,history,state.mask,state.graph)
                    value,_,rr,_=apply(pred[0])
                    losses.append(value)
                    trial=op.x[:n].double()
                    force=-rr.double()
                    physics.append({'net_up_N':float(force[:,2].sum()),'torque_Nm':float((trial[:,0]*force[:,1]-trial[:,1]*force[:,0]).sum())})
            finally:
                for p,start,grad in selected:p.copy_(start)
            results['fd'][f'{which}_{drop}']=dict(predicted_drop=drop,minus=losses[0],plus=losses[1],measured_drop=(losses[1]-losses[0])/2,physics_minus_plus=physics)
    results['repeat_loss']=apply()[0]
    (out/f'gradient_path_{k}.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results),flush=True)
