"""Production short-window median clipping + EMA proximal Graph Mamba."""
import gc, json, math, os, random, time, sys, hashlib
from dataclasses import replace
from pathlib import Path
import torch, fb, graph_policy as gp, arms
from operator_norm import value_norm
from nedo.train import runner
from nedo.config import save_checkpoint

root=Path(__file__).resolve().parent/'full'
bench=os.environ['SCORING']
assert bench in ('raw','damped')
end=500000
if bench:
    for tag in ['live','ema']:(root/tag).mkdir(parents=True,exist_ok=True)
beta=.999
lam=.03
marks={10000,50000,100000,200000,300000,400000,500000}
class Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx,d,amp,stats):
        ctx.save_for_backward(amp)
        ctx.stats=stats
        return d
    @staticmethod
    def backward(ctx,g):
        amp,=ctx.saved_tensors
        length=g.flatten(1).norm(dim=1)
        live=length>0
        count=live.float().sum().clamp_min(1.)
        ordered=length.masked_fill(~live,torch.inf).sort().values
        med=ordered.gather(0,((count.long()-1)//2).view(1)).nan_to_num(posinf=0.)[0]
        scale=(3*med/length.clamp_min(1.e-30)).clamp_max(1.)
        rms=(((length*scale).square().sum()/count).sqrt()).clamp_min(1e-30)
        inv=torch.where((amp>0)&live[:,None,None],amp.reciprocal(),0.)
        ctx.stats.copy_(torch.stack([((length>3*med)&live).float().sum(),live.float().sum()]))
        return (g*scale[:,None,None]/rms)*inv,None,None

def setup(net):
    arms.configure('log')
    stats=torch.zeros(2,device='cuda')
    gp.normalize_operator=lambda d,v,state:Clip.apply(d,value_norm(v,state),stats) if d.requires_grad else d
    return stats

def restore_pool(saved,cfg):
    if not saved['queue']:
        rng=random.Random()
        rng.setstate(saved['shuffle'])
        saved['queue']=sorted(saved['families'])
        rng.shuffle(saved['queue'])
        saved['shuffle']=rng.getstate()
    saved['source']=saved['queue'].pop()
    saved['until']=saved['until']+(600 if saved['until']<10000 else 2400)
    return saved

def main():
    dev=torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction((12<<30)/torch.cuda.get_device_properties(dev).total_memory)
    torch.compiler.config.force_cudagraph_gc=False
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    cfg=replace(cfg,solver=replace(cfg.solver,initialization='adaptive'),train=replace(cfg.train,pool_size=8,batch_size=8))
    torch.manual_seed(317)
    gen=torch.Generator().manual_seed(317)
    net=gp.GraphPolicy('mamba-row-soc').to(dev).train()
    stats=setup(net)
    params=list(net.parameters())
    opt=gp.optimizers(net,cfg.train,runner.learning_rate(cfg.train,0))
    protocol=dict(seed=317,arm='log',symlog_ref=arms.ref,graph_model=net.model,lam=lam,beta=beta,
        gradient_normalization='lower_median3_batch_rms_joint_value_v1',objective='frozen_schur_plus_post_soc_fb',
        lr_factor_after_6000=.1,config=cfg.to_dict(),steps=end,params=sum(p.numel() for p in params),
        batch=8,tf32=False,search='residual_1d',scoring=bench,
        termination='native_finite_geometry_only', eval_steps=sorted(marks),dt=1/300)
    checkpoint=root/'checkpoint.pt'
    start=0;saved=None
    if not checkpoint.exists():
        checkpoint=root/'initial6000.pt'
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        old_policy=ck['protocol']['termination']
        assert old_policy in (protocol['termination'],'post_rms_gt_4x_frame_start_or_zero')
        assert all(ck['protocol'][k]==v for k,v in protocol.items() if k not in ('steps','eval_steps','termination'))
        protocol['guard_from_step']=ck['protocol'].get('guard_from_step',ck['step']+1)
        protocol['local_geometry_from_step']=ck['protocol'].get('local_geometry_from_step',ck['step']+1)
        if 'local_geometry_from_step' not in ck['protocol'] and old_policy==protocol['termination']:
            dest=root/f"before_local_geometry_{ck['step']:06d}.pt"
            if not dest.exists():save_checkpoint(dest,ck)
        if old_policy!=protocol['termination']:
            dest=root/f"before_guard_{ck['step']:06d}.pt"
            if not dest.exists():save_checkpoint(dest,ck)
            print('changed termination',old_policy,protocol['termination'],ck['step']+1,flush=True)
        if checkpoint.name=='initial6000.pt':assert ck['step']==6000
        checkpoint=root/'checkpoint.pt'
        start=ck['step']
        if start>=end:return
        net.load_state_dict(ck['network'])
        for tag,o in opt.items():
            o.load_state_dict(ck['opts'][tag])
            for group in o.param_groups:group['lr']=float(group['lr'])
        saved=restore_pool(ck['pool'],cfg)
        gen.set_state(ck['gen'])
        ema=[p.to(dev) for p in ck['ema']]
        print('resume',start,saved['source'],flush=True)
    else:
        if (root/'train.jsonl').exists():raise RuntimeError('Refusing to overwrite logs without checkpoint')
        ema=[p.detach().clone() for p in params]
    protocol.setdefault("guard_from_step",1)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    optim=runner.GraphedOptimizers(opt,net,dev,8)
    pool=fb.Pool(cfg,net,dev,gen,step=start,saved=saved)
    def weights(k):
        for tag in ('live','ema'):
            state=net.state_dict()
            if tag=='ema':
                for (key,p),avg in zip(net.named_parameters(),ema,strict=True):
                    assert p.shape==avg.shape
                    state[key]=avg
            save_checkpoint(root/tag/f'weights_{k:06d}.pt',dict(**protocol,network=state,step=k,iteration=k,averaged=tag=='ema'))
        (root/f'ready_{k:06d}').touch()
    if not start:weights(0)
    acc=torch.zeros(9,device=dev)
    peak=torch.zeros((),device=dev)
    scored_peak=torch.zeros_like(peak)
    last=start; tm=time.monotonic()
    log=open(root/'train.jsonl','a',buffering=1)
    prior=[None]*8
    triggered=zero=short=0
    geom=first=eligible_start=at15=late=late_scored=0
    sum_alpha=valid_count=zero_scored=updates=0.
    for k in range(start+1,end+1):
        rate=runner.learning_rate(cfg.train,k)*(.1 if k>6000 else 1.)
        optim.set_lr(rate)
        ids=torch.randperm(8,generator=gen).tolist()
        w=pool.world
        if w.warm==0:
            ss=[(str(s.clip),s.check['frame'],s.budget,s.probe.clip.fb_scale,s.physics.fb_width) for s in pool.episodes]
            print('block',k,pool.source,hashlib.sha256(repr(ss).encode()).hexdigest()[:16],flush=True)
        ok,finite,post,pre=w.run(ids)
        if not finite:raise FloatingPointError(f'nonfinite at {k}')
        done=[]
        geom+=sum(w.last_geometry_failed)
        for i,valid,r0,r,alpha,used in zip(ids,ok,pre,post,w.last_alpha,w.last_score_ok,strict=True):
            s=pool.episodes[i]
            outer=s.budget-s.remaining+1
            if outer==1:
                prior[i]=r0
                first+=1
                eligible_start+=int(s.budget>=15)
            at15+=int(outer==15)
            late+=int(outer>=15)
            late_scored+=int(outer>=15 and used)
            # Record the old criterion only. It cannot reset the current rollout.
            trigger=valid and alpha>0 and arms.should_end(r0,r,prior[i])
            triggered+=int(trigger)
            if valid:
                valid_count+=1
                zero+=int(alpha==0)
                zero_scored+=int(alpha==0 and used)
                short+=int(0<alpha<1)
                sum_alpha+=alpha
            if valid:done.append((i,None))
            else:pool.reset(i,k)
        with torch.no_grad():
            if w.contributed and (bench=="raw" or any(a>0 and used for a,used in zip(w.last_alpha,w.last_score_ok))):
                updates+=1
                g=[p.grad for p in params]
                torch._foreach_add_(g,torch._foreach_sub(params,ema),alpha=8*lam)
                optim.step(g,8)
                torch._foreach_lerp_(ema,params,1-beta)
            pool.accept_many(done,k)
            acc[:5].add_(w.diagnostics)
            acc[5:7].add_(stats)
            acc[7].add_(w.contributed)
            maxmm=w.history.dx.abs().amax()*1000
            acc[8].add_(maxmm>100)
            torch.maximum(peak,maxmm,out=peak)
            torch.maximum(scored_peak,w.scored_peak_mm,out=scored_peak)
            if k==start+1 or k%100==0 or k==end:
                norm=lambda ts:torch.stack(torch._foreach_norm(ts)).norm()
                a,b,n,t,r,nclip,nlive,c,big=acc.tolist()
                m=max(c,1)
                now=time.monotonic()
                z=dict(step=k,source=pool.source,steps_per_s=(k-last)/(now-tm),lr=rate,accepted=c/(8*(k-last)),merit=a/m,
                    alpha_mean=sum_alpha/max(valid_count,1),zero_frac=zero/max(valid_count,1),short_frac=short/max(valid_count,1),
                    terminate_4x_frac=0.,would_terminate_4x_frac=triggered/max(valid_count,1),
                    guard_from_step=protocol['guard_from_step'],continued_frac=valid_count/(8*(k-last)),
                    geometry_reset_frac=geom/(8*(k-last)),invalid_reset_frac=(8*(k-last)-valid_count-geom)/(8*(k-last)),
                    first_frac=first/(8*(k-last)),starts_ge15=eligible_start,reached15=at15,
                    late_frac=late/(8*(k-last)),late_scored_frac=late_scored/max(c,1),
                    invalid_score_frac=(valid_count-c)/max(valid_count,1),zero_scored=zero_scored,updates=updates,
                    natural_J=b/m,soc_J=(n+t)/m,balance_N=r/m,clip_fraction=nclip/max(nlive,1),active=nlive,
                    grad_norm=norm([p.grad for p in params]).item(),weight_norm=norm(params).item(),
                    ema_distance=norm(torch._foreach_sub(params,ema)).item(),out_norm=net.out.weight.norm().item(),
                    peak_mm=peak.item(),scored_peak_mm=scored_peak.item(),over100mm=big/(k-last),graph=w.capture is not None and optim._graph is not None,
                    timestamp=time.time())
                print(json.dumps(z,allow_nan=False),file=log)
                print(k,pool.source,round(z['steps_per_s'],1),round(z['accepted'],3),round(z['clip_fraction'],3),round(z['balance_N'],5),flush=True)
                if c==0 and k-last>=100:raise FloatingPointError(f'zero valid through {k}')
                geom=first=eligible_start=at15=late=late_scored=0
                last=k;tm=now;acc.zero_();peak.zero_();scored_peak.zero_();triggered=zero=short=0;sum_alpha=valid_count=zero_scored=updates=0.
        del w
        if k>=pool.until or k==end:
            pool.sampler.rng.seed(317+k);gen.manual_seed(317+k)
            snapshot=dict(protocol=protocol,network=net.state_dict(),opts={tag:o.state_dict() for tag,o in opt.items()},
                gen=gen.get_state(),pool=dict(**pool.checkpoint(),families=sorted(pool.sampler.catalog)),ema=ema,step=k)
            save_checkpoint(checkpoint,snapshot)
            if k in {600,1200,1800,6000,end} or k//50000>(k-2400)//50000 and k>=50000:
                save_checkpoint(root/f'resume_{k:06d}.pt',snapshot)
        if k in marks or k%10000==0:weights(k)
        if k<end:pool.prepare_pending()
    log.close()
if __name__=='__main__':
    gc.collect();gc.freeze()
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),fb.gpu.stream(fb.gpu.Stream(handle=st.cuda_stream)):main()
