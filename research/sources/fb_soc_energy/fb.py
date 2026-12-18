from training.pair_contact import activate
activate()
import torch, numpy as np, os, sys, gc, inspect, json, math, random
from pathlib import Path
from enjade.common import runtime as gpu
from training.enjade_dual_training import NativeDualTraining
from training.clothtransformer_online import SampleExhausted
from fixed_sampler import RecordedRolloutSampler
from arena import Area
from nedo.train import runner, load_train_config
from nedo.train.pool import horizons
from nedo.train.batch import _valid_scales, _grads_finite_tensor
from nedo.state import History
from triton_graph import SymmetricTritonGraph
from yielding import pause_if_requested,requested

from soc import Operator
from transition_graph import launch


from per_sample import sample_step, backward_unit
from nedo.nn.network import node_features,MIN_LOG_SCALE
def exact_step(net,grad,history,mask,graph):
    features,raw=node_features(gradient=grad,history=history,pinned=mask)
    h,d=net.encode(features.flatten(0,1),graph)
    ctrl=net.scale_controller(h.reshape(*grad.shape[:2],-1).mean(dim=1,keepdim=True))
    scale=(history.log_scale+ctrl).clamp_min(MIN_LOG_SCALE)
    dx=scale.exp()*d.reshape_as(grad)
    return dx,History(raw,dx,scale)


class WorldBatch:
    def __init__(self,samples,net,b):
        self.samples=samples
        self.owners=[s.owner for s in samples]
        self.backend=be=NativeDualTraining(self.owners,quadratic=False,energy_diagonal=False)
        if getattr(Operator,'requires_full_refresh',False):
            evaluate_native=be.evaluate_native
            def refresh_native(owner,*,first,refresh=True):
                if refresh:
                    owner.refresh_outer(first)
                evaluate_native(owner,first=first,refresh=False)
            be.evaluate_native=refresh_native
        self.net=net
        self.b=b
        self.streams=[gpu.Stream() for _ in samples[:-1]]
        self.status=[torch.from_dlpack(o.integration.status)[0,2] for o in self.owners]
        self.diag=[torch.from_dlpack(o.assembly.data.diagnostic).flatten() for o in self.owners]
        self.rhs=be.baseline_rhs if be.quadratic else [be.outputs[o] for o in self.owners]
        clip=samples[0].probe.clip
        assert all(s.physics.hz==300 for s in samples)
        idx=np.flatnonzero(~clip.pinned)
        self.idx=torch.as_tensor(idx,device='cuda')
        n=len(idx)
        self.n=n
        self.mask=torch.zeros(n,dtype=torch.bool,device='cuda')
        faces=[];off=0
        for mesh,fixed,_ in clip.fixed:
            if not fixed:
                faces.append(np.asarray(mesh.faces,dtype=np.int64)+off)
                off+=len(mesh.vertices)
        assert off==n
        f=torch.as_tensor(np.concatenate(faces),device='cuda')
        e=torch.cat([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
        e=torch.unique(torch.cat([e,e.flip(1)]),dim=0)
        self.edges=e[e[:,0]<e[:,1]].T.contiguous()
        rest=torch.as_tensor(np.stack([s.probe.clip.rest[~s.probe.clip.pinned] for s in samples]),device='cuda').float()
        self.limit=(rest[:,self.edges[0]]-rest[:,self.edges[1]]).square().sum(-1)*16
        self.graph=SymmetricTritonGraph.build(torch.cat([e+j*n for j in range(b)]).T,b*n)
        self.hist=net.initial_history(rest)
        self.sel=torch.arange(b,device='cuda')
        self.contributed=0
        assert torch.equal(self.idx,torch.arange(n,device='cuda'))
        self.local=Operator(be,self.owners,n,net.training)
        for o in self.owners:be.force[o]=lambda:None
        self.diagnostics=rest.new_zeros(5)
        self.capture=None
        self.warm=0
        self.params=list(net.parameters())
        for p in self.params:
            if p.grad is None:p.grad=torch.zeros_like(p)
    def stage(self,fn):
        caller=gpu.current_stream()
        with gpu.concurrent_worlds():
            for o,st in zip(self.owners[:-1],self.streams):
                st.wait_stream(caller)
                with gpu.stream(st):
                    if getattr(self.local,'requires_full_refresh',False):
                        with torch.cuda.stream(torch.cuda.ExternalStream(st.cuda_stream)):
                            fn(o)
                    else:
                        fn(o)
            fn(self.owners[-1])
            for st in self.streams:caller.wait_stream(st)
    def prepare(self,ids,cold):
        todo={self.owners[i] for i in ids}
        def run(o):
            if o not in todo:return
            def init():
                self.backend.evaluate_native(o,first=1,refresh=False)
                self.local.refresh([o])
            launch(o,'prepare',init)
        if not self.warm:
            self.stage(lambda o:self.backend.evaluate_native(o,first=1,refresh=False) if o in todo else None)
            self.local.refresh(todo)
        else:self.stage(run)
        if cold:
            self.hist.last_gradient[cold]=0
            self.hist.last_update[cold]=0
            self.hist.log_scale[cold]=math.log(self.net.initial_scale)
    def force(self):
        return torch.stack(self.rhs).index_select(0,self.sel).index_select(1,self.idx)
    def valid(self,rhs):
        return (torch.stack(self.status).index_select(0,self.sel)==0)&(torch.stack(self.diag).index_select(0,self.sel)==0).all(1)&torch.isfinite(rhs).flatten(1).all(1)
    def step(self,train):
        be=self.backend
        sel=self.sel
        pre=self.force()
        good=self.valid(pre)
        h=self.hist
        history=History(*(t.index_select(0,sel) for t in (h.last_gradient,h.last_update,h.log_scale)))
        grad=torch.where(good[:,None,None],-pre,0.)
        if train:
            dx,hn,leaves=sample_step(self.net,grad,history,self.mask,self.graph)
        else:
            dx,hn=exact_step(self.net,grad,history,self.mask,self.graph)
        with torch.no_grad():
            ok=good & _valid_scales(hn.log_scale) & torch.isfinite(dx).flatten(1).all(1)
            delta=dx.new_zeros((len(self.samples),self.n,3)).index_copy_(0,sel,torch.where(ok[:,None,None],dx,0))
            full=delta.new_zeros((len(self.samples),len(be.trials[0]),3)).index_copy_(1,self.idx,delta)
            enabled=ok.new_zeros(len(self.samples)).index_copy_(0,sel,ok)
            if not train and hasattr(self,"search"):
                full=self.search(full)
                hn=History(hn.last_gradient,full.index_select(0,sel).index_select(1,self.idx),hn.log_scale)
            be.load_proposal(full,enabled)
            self.local.recover(full)
            be.advance(self.stage)
            self.local.refresh(self.owners,2)
            post=self.force()
            ok=ok & self.valid(post)
            if train:
                q,g,balance,normal,tangent,residual=self.local.score(self,post)
                ok=ok & torch.isfinite(g).flatten(1).all(1) & torch.isfinite(q)
            for dst,src in zip((h.last_gradient,h.last_update,h.log_scale),(hn.last_gradient,hn.last_update,hn.log_scale)):
                dst.index_copy_(0,sel,src)
            rms=post.square().mean((1,2)).sqrt()
            eligible=ok
            if train:
                g=torch.where(eligible[:,None,None],g,0.)
                self.contact_objective=torch.where(eligible,q,0.)
                values=torch.stack([q,balance,normal,tangent,residual.square().mean((1,2)).sqrt()],1)
                self.diagnostics.copy_(torch.where(eligible[:,None],values,0.).sum(0))
        if train:
            grads=[p.grad for p in self.params]
            self.grad_stats=backward_unit(dx,leaves,g,eligible,self.params)
            finite=_grads_finite_tensor(grads)
        else:finite=ok.new_ones(())
        self.result=torch.cat([ok.float(),finite.float().view(1),eligible.float().sum().view(1),rms,pre.square().mean((1,2)).sqrt()])
    def run(self,selected,train=True):
        self.sel.copy_(torch.as_tensor(selected,dtype=torch.long))
        if self.warm<2:
            self.step(train); self.warm+=1
        else:
            if self.capture is None:
                self.capture=torch.cuda.CUDAGraph()
                stream=torch.cuda.Stream()
                with gpu._suspend_capture_gc(),torch.cuda.graph(self.capture,stream=stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
                    self.step(train)
            self.capture.replay()
        a=self.result.tolist();b=self.b
        self.contributed=int(a[b+1])
        return a[:b],bool(a[b]),a[b+2:2*b+2],a[2*b+2:]
    def commit(self,ids):
        done={self.owners[i] for i in ids}
        self.stage(lambda o:launch(o,'commit',o.commit_frame) if o in done else None)
        x=torch.stack([self.backend.trials[i] for i in ids]).index_select(1,self.idx)
        diff=x[:,self.edges[0]]-x[:,self.edges[1]]
        return ((torch.stack([self.status[i] for i in ids])==0)&torch.isfinite(x).flatten(1).all(1)&((diff.square().sum(-1)>self.limit[ids]).float().mean(1)<=.05)).tolist()

class Pool:
    def __init__(self,config,network,device,generator,*,saved=None,step=0):
        self.net=network; self.cfg=config.train; self.gen=generator; self.step=step
        d=next(Path('../..').glob('publish.*/dataset')).resolve()
        roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
        self.sampler=RecordedRolloutSampler(roots,split='train',seed=config.seed,online_physics=True,quadratic=getattr(Operator,'requires_full_refresh',False))
        self.dataset=[p for group in self.sampler.catalog.values() for p in group]
        self.resets=0;self.pending=set();self.queue=[];self.rng=random.Random(config.seed)
        if saved:
            self.resets=saved['resets'];self.queue=saved['queue'];self.rng.setstate(saved['shuffle']);self.sampler.rng.setstate(saved['sampler'])
        self.world=None
        self.rotate()
        network.pool=self
    def checkpoint(self):
        return dict(resets=self.resets,queue=self.queue,shuffle=self.rng.getstate(),sampler=self.sampler.rng.getstate(),source=self.source,cold_restart=True)
    def initialize(self,s):
        cfg=self.cfg
        available=[k for k in horizons(cfg,self.step) if sum(getattr(t,'horizon',0)==k for t in self.episodes if t is not s)<cfg.horizon_caps.get(k,cfg.pool_size)]
        s.horizon=available[int(torch.randint(len(available),(),generator=self.gen))]
        s.budget=cfg.iteration_budgets[int(torch.randint(len(cfg.iteration_budgets),(),generator=self.gen))]
        s.remaining=s.budget;s.recorded_window_length=1;s.can_continue=False
    def rotate(self):
        torch.cuda.synchronize()
        if self.world is not None:
            self.world=None;self.episodes=[];self.sampler.area=None;gc.collect();torch.cuda.empty_cache()
        for _ in range(32):
            if not self.queue:
                self.queue=sorted(self.sampler.catalog);self.rng.shuffle(self.queue)
            self.source=self.queue.pop()
            area=self.sampler.area=Area()
            try:
                with area:
                    self.episodes=self.sampler.sample_batch(self.source,batch_size=self.cfg.pool_size,max_attempts=32)
                    self.world=WorldBatch(self.episodes,self.net,self.cfg.batch_size)
                break
            except SampleExhausted:
                torch.cuda.synchronize();gc.collect()
        else:raise RuntimeError('no valid worlds')
        for s in self.episodes:self.initialize(s)
        self.world.prepare(range(len(self.episodes)),[])
        self.pending.clear()
        self.until=self.step+(600 if self.step<10000 else 2400)
        used=(torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])/2**30
        if getattr(Operator,'requires_full_refresh',False) or os.environ.get('BALANCE_ARM') in ('base','net'):
            import subprocess
            rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                                          '--format=csv,noheader,nounits'],text=True)
            usage=[int(mib) for pid,mib in (row.split(',') for row in rows.splitlines()) if int(pid)==os.getpid()]
            if len(usage)!=1:raise RuntimeError('Cannot verify training process GPU memory')
            used=usage[0]/1024
        print('pool',self.step,self.source,self.world.n,round(used,2),flush=True)
        if used>22:raise RuntimeError('GPU memory cap')
    def reset(self,i,step):
        self.step=step;self.pending.add(i);self.episodes[i].can_continue=False
    def accept_many(self,completed,step):
        self.step=step
        due=[]
        for i,_ in completed:
            s=self.episodes[i];s.remaining-=1
            if not s.remaining:due.append(i)
        if due:
            for i,ok in zip(due,self.world.commit(due)):
                self.episodes[i].can_continue=ok
                self.pending.add(i)
    def prepare_pending(self):
        if self.step>=self.until:return self.rotate()
        if not self.pending:return
        ids=sorted(self.pending);cold=[]
        try:self.sampler.reseed([self.episodes[i] for i in ids],self.world.stage,window=128,continuous=True)
        except SampleExhausted:return self.rotate()
        for i in ids:
            s=self.episodes[i]
            if s.check['continued']:s.remaining=s.budget
            else:self.initialize(s);cold.append(i)
        self.resets+=len(cold)
        self.world.prepare(ids,cold);self.pending.clear()

class Batch:
    def __init__(self,net):self.pool=net.pool;self.stats=[0,0,0];self.rms=[];self.count=0;self.used=0
    def iterate_and_backward(self,episodes,selected,**kw):
        ok,finite,post,pre=self.pool.world.run(selected)
        self.grad_stats=self.pool.world.grad_stats
        self.last_diag=self.pool.world.diagnostics
        self.source=self.pool.source
        self.used=self.pool.world.contributed if finite else 0
        self.count+=self.used
        valid=[(i,None) for i,v in zip(selected,ok) if v]
        self.stats[0]+=len(valid) if finite else 0;self.stats[1]+=len(selected)
        self.stats[2]+=sum(v and a<b for v,a,b in zip(ok,post,pre))
        self.post=[a for a,v in zip(post,ok) if v]
        self.rms.extend(self.post)
        if not finite: print('nonfinite update',self.pool.step+1,self.pool.source,self.last_diag.tolist(),flush=True)
        return valid,None,finite
    def metrics(self):
        a,b,c=self.stats;self.stats=[0,0,0]
        rms,self.rms=self.rms,[]
        e,d,n,v,r=self.last_diag.tolist()
        denom=max(self.used,1)
        count,self.count=self.count,0
        raw,unit,avg=self.grad_stats.tolist()
        return dict(raw_sample_grad_max=raw,unit_sample_grad_max=unit,mean_grad_norm=avg,backprop_fraction=count/b,backprop_samples=self.used,contact_objective_J=e/denom,contact_work_J=d/denom,soc_J=(n+v)/denom,soc_scalar_J=n/denom,soc_vector_J=v/denom,balance_rms=r/denom,source=self.source,post_fb_rhs_rms_median=float(np.median(rms)) if rms else None,
                    post_fb_rhs_rms_p90=float(np.percentile(rms,90)) if rms else None,accepted_fraction=a/b,descent_fraction=c/b,
                    grad_norm=float(torch.stack(torch._foreach_norm([p.grad for p in self.pool.net.parameters()])).norm()),
                    memory_gib=round((torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])/2**30,2))

LEGACY_OBJECTIVE = 'full post-trial native bulk energy gradient + mixed work -lambda dot Jd + SOC-FB gap, differentiated branch recovery, random initialization and official LR from step 1 with fresh Muon, updated branch VJP, unit per-sample gradients'

def main(objective=LEGACY_OBJECTIVE, record_hook=None, checkpoint_hook=None):
    cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
    from dataclasses import replace
    batch=int(os.environ.get('NEDO_BATCH','8'))
    cfg=replace(cfg,train=replace(cfg.train,pool_size=batch,batch_size=batch))
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
    ck=out/'checkpoint.pt';steps=int(sys.argv[2])
    if ck.exists() and json.loads((out/"protocol.json").read_text())['overrides']['gradient'] != objective:raise ValueError("Incompatible objective for resume")
    if ck.exists() and torch.load(ck,map_location='cpu',weights_only=True)['step']>=steps:return
    torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.compiler.config.force_cudagraph_gc=False
    runner.EpisodePool=Pool;runner.TrainingBatch=Batch
    code=inspect.getsource(runner.train)
    code=code.replace('        log_step =','        pause_if_requested(torch.cuda.synchronize)\n        log_step =').replace('"contact_scale": scale,','"contact_scale": None, **batch.metrics(),').replace('if step % config.train.save_every == 0 or step == total_steps:', 'if step % config.train.save_every == 0 or step == total_steps or requested():').replace('    return output / "checkpoint.pt"','            if requested(): raise SystemExit(75)\n    return output / "checkpoint.pt"')
    code=code.replace('optim.step(gradients, len(selected))','if batch.used: optim.step(gradients, len(selected))').replace('Average after backward because NormalizeBackward cancels loss scaling.', 'Undo the fixed batch multiplier after valid-sample averaging.').replace('Rejected samples contribute zero to this mean.', 'Truncated anchors still advance their rollout.')
    code=code.replace('sum(values) / len(values) if values else None','sum(values) / batch.used if values and batch.used else None')
    assert 'rate = learning_rate(config.train, step)' in code
    code=code.replace('    optimizers = build_optimizers(network, config.train)',"""    if resume is None:
        torch.save(dict(network=network.state_dict(),step=0,seed=config.seed), output / 'initial.pt')
    optimizers = build_optimizers(network, config.train)""")
    if record_hook is not None:
        code=code.replace('        if step % config.train.save_every', '            record_hook(record)\n\n        if step % config.train.save_every')
        runner.__dict__['record_hook']=record_hook
    if checkpoint_hook is not None:
        code=code.replace('            if requested(): raise SystemExit(75)', '            if requested(): raise SystemExit(75)\n            checkpoint_hook(output,step,total_steps)')
        runner.__dict__['checkpoint_hook']=checkpoint_hook
    (out/'loop.py.txt').write_text(code)
    runner.__dict__.update(pause_if_requested=pause_if_requested,requested=requested)
    exec(compile(code,'loop.py.txt','exec'),runner.__dict__)
    (out/'protocol.json').write_text(json.dumps(dict(upstream=cfg.to_dict(),overrides=dict(operator='local shell factors, one prediction, regularized SOC-FB Schur, trial branch solve, no Jacobi estimate',physics='enjade geometry hybrid DAT, no native dual recovery, no cubic stiffness ramp',gradient=objective,data='generated enjade, 300 Hz, randomized shell and contact',world_refresh='600 then 2400, topology grouped',resume='cold pool')),indent=2))
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        runner.train(cfg,out,resume=ck if ck.is_file() else None,steps=steps)
if __name__=='__main__':main()
