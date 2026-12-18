"""Inference-only same-start diagnosis of the failed obstacle validation."""
from pathlib import Path
import fb,torch,json,gc,sys,os,hashlib,math
import numpy as np
from dataclasses import asdict
from training.clothtransformer_online import SampleExhausted
from nedo.state import History
from enjade.model.data import TransitionPhase
ds=Path(os.environ['NEDO_DATASET'])
cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
root=Path('../nedo-fb-natural-schur-soc-500k/run')
here=Path('diagnose')
def seed_state(sm):
    for family in sorted(sm.catalog):
        if family=='obstacle':
            return sm.rng.getstate()
        area=sm.area=fb.Area()
        try:
            with area:sample=sm.sample_batch(family,batch_size=1,max_attempts=32)[0]
        except SampleExhausted:continue
        torch.cuda.synchronize()
        del sample
        gc.collect()
def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
def norm(x):
    return float(x.double().square().sum(-1).mean().sqrt())
def active(op):
    ii=op.inputs[1][0,:int(op.inputs[0][0,1])].long()
    ii=ii[(ii>=0)&(ii<op.cap)]
    m=op.inputs[3].reshape(-1,8)[ii,:3]
    p=op.plane
    pl=p[2].reshape(-1,p[2].shape[2])[:,:3][p[1].reshape(-1)!=0] if op.p else m[:0]
    return len(m),len(pl),float(m.norm()),float(pl.norm())
def run(sm,state,ckpt,step,adaptive,warm=True,arm='base',k0=6,once=False):
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    saved=torch.load((Path('run') if ckpt=='new' else root)/f'weights_{step:06}.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(saved['network'])
    sm.rng.setstate(state)
    area=sm.area=fb.Area()
    with area:
        sample=sm.sample_batch('obstacle',batch_size=1,max_attempts=32)[0]
        w=fb.WorldBatch([sample],net,1)
    assert str(sample.clip)=='obstacle/obstacle-0000-r.npz' and sample.check['frame']==3
    o=w.owners[0];op=w.local.contacts[o];pr=w.predictors[o]
    x0=op.x.clone();tg=op.free.target.clone()
    if not adaptive:
        pr.initialize=lambda cold:None
    if not warm:
        saved_refresh=w.local.refresh
        def zero(owners,mode=0):
            if mode==0:
                op.inputs[3].view(-1,8)[:,:3].zero_()
                if op.p:op.plane[2][...,:3].zero_()
            return saved_refresh(owners,mode)
        w.local.refresh=zero
    w.prepare([0],[0])
    stats=dict(weight=ckpt,step=step,adaptive=adaptive,warm=warm,arm=arm,k0=k0,once=once,
        clip=sample.clip,frame=sample.check['frame'],n=w.n,physics=asdict(sample.physics),
        target=digest(tg),native_x0=digest(x0),x0=digest(op.x),
        initial_diff=(op.x-x0)[:w.n].mean(0).tolist(),initial_diff_max=(op.x-x0)[:w.n].abs().amax(0).tolist(),
        drop_max=float(pr.drop.max()) if adaptive else None,initial_contacts=active(op),
        force0=norm(op.rhs[:w.n]),pre0=norm(w.force()),steps=[])
    assert torch.equal(op.free.target,tg)
    if arm!='base':
        if arm.startswith("swap"):
            other=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
            other.load_state_dict(torch.load('run/weights_200000.pt',map_location='cpu',weights_only=True)['network'])
        def hook(module,inputs,kw,output):
            dx,h=output
            if k<k0 or (once and k!=k0):return output
            prev=w.hist.log_scale
            if arm.startswith("swap"):
                dx2,h2=other(**kw)
                if arm=='swap_scale':ls=h2.log_scale
                elif arm=='swap_both':return dx2,h2
                elif arm=='swap_direction':
                    dx2=dx2*torch.exp(h.log_scale-h2.log_scale)
                    return dx2,History(h.last_gradient,dx2,h.log_scale)
            elif arm=='hold':ls=prev.clone()
            elif arm=='limit_growth':ls=torch.minimum(prev+math.log(1.25),h.log_scale)
            elif arm=='hold_z':
                ls=h.log_scale.clone();ls[:,:,2]=prev[:,:,2]
            elif arm=='hold_xy':
                ls=h.log_scale.clone();ls[:,:,:2]=prev[:,:,:2]
            elif arm=='damp':
                ls=h.log_scale+math.log(.5)
            else:raise ValueError(arm)
            dx=dx*torch.exp(ls-h.log_scale)
            return dx,History(h.last_gradient,dx,ls)
        net.register_forward_hook(hook,with_kwargs=True)
    for k in range(1,16):
        x=op.x.clone();previous=w.hist.log_scale.clone()
        w.step(False)
        loss,_,quad,cn,ct,r=w.local.score(w,w.force())
        valid=bool(w.result[0]) and bool(torch.isfinite(loss).all())
        scale=w.hist.log_scale.exp().reshape(3)
        u=w.hist.last_update[0]
        delta=(op.x-x)[:w.n]
        stats['steps'].append(dict(outer=k,valid=valid,force=float(r.square().sum(-1).mean().sqrt()),
            merit=float(loss[0]),soc=float(cn[0]+ct[0]),quad=float(quad[0]),
            gain=(scale/previous.exp().reshape(3)).tolist(),scale=scale.tolist(),max_mm=float(u.norm(dim=1).max()*1000),
            rms_mm=norm(u)*1000,trial_mm=norm(delta)*1000,direction_rms=(u/scale).square().mean(0).sqrt().tolist(),
            contacts=active(op),rhs=norm(w.force())))
        if not valid:break
    stats['commit']=bool(w.commit([0])[0]) if valid else False
    print(ckpt,step,'A' if adaptive else 'N','warm' if warm else 'zero',arm,k0,'force0 %.4g last %.5g peak_mm %.5g commit'%(stats['force0'],stats['steps'][-1]['force'],max(z['max_mm'] for z in stats['steps'])),stats['commit'],flush=True)
    torch.cuda.synchronize()
    return stats
@torch.no_grad()
def main(name):
    gc.collect();gc.freeze()
    sampler=fb.RecordedRolloutSampler([ds/x for x in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=317,online_physics=True,quadratic=True)
    st=here/'rng.json'
    if st.exists():
        v=json.loads(st.read_text())
        state=(v[0],tuple(v[1]),v[2])
    else:
        state=seed_state(sampler)
        st.write_text(json.dumps(state))
    if name=='grid':
        cases=[('new',250000,a,w) for a in [True,False] for w in [True,False]]
        cases+=[(source,step,a,True) for source,step in [('prior',250000),('prior',500000),('new',200000),('new',230000),('new',240000),('new',260000),('new',270000)] for a in [True,False]]
    elif name=='check':
        cases=[('new',250000,a,True) for rep in range(4) for a in [True,False]]
    elif name=='repeat':
        cases=[('new',250000,True,True,arm,8,True) for i in range(5) for arm in ('base','hold','swap_scale','swap_direction')]
    elif name=='once':
        cases=[('new',250000,True,True,arm,k,True) for k in (6,7,8,9) for arm in ('swap_scale','swap_direction','swap_both','hold')]
    elif name=='cross':
        cases=[('new',250000,True,True,arm,k) for k in (5,6,7,8) for arm in ('swap_scale','swap_direction','swap_both','hold')]
    elif name=='scale':
        cases=[('new',250000,a,True,arm,k) for a in [True,False] for k in (8,9) for arm in ('hold','hold_z','hold_xy','limit_growth','damp')]
    rows=[]
    for args in cases:
        z=run(sampler,state,*args);rows.append(z)
        assert z['physics']==rows[0]['physics'] and z['target']==rows[0]['target'] and z['native_x0']==rows[0]['native_x0']
        (here/(name+'.json')).write_text(json.dumps(rows,indent=1,allow_nan=False))
        gc.collect()
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main(sys.argv[1])
