from training.pair_contact import activate
from pathlib import Path
activate(Path(__file__).resolve().parents[1] / "enjade_runtime")
import torch, numpy as np, os, sys, gc, inspect, json, math, random
from enjade.common import runtime as gpu
from training.enjade_dual_training import NativeDualTraining
from soc_backend import SOCBackend
from training.clothtransformer_online import SampleExhausted
from fixed_sampler import RecordedRolloutSampler
from arena import Area
from nedo.train import runner, load_train_config
from nedo.train.pool import horizons
from nedo.train.batch import _valid_scales, _grads_finite_tensor
from graph_policy import Rollout
from contact_scale import add_sensitivity
from triton_graph import SymmetricTritonGraph
from yielding import pause_if_requested,requested

from soc import Operator
import minres_step
from predictor import AdaptiveTrial
from transition_graph import launch


class WorldBatch:
    def __init__(self,samples,net,b):
        self.samples=samples
        self.owners=[s.owner for s in samples]
        backend=SOCBackend if net.training and os.getenv("NEDO_SOC_SETUP","1")=="1" else NativeDualTraining
        self.backend=be=backend(self.owners,quadratic=False,energy_diagonal=False)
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
        from scene_topology import graph
        (self.edges,self.graph),self.reused=graph(clip,n,b)
        rest=torch.as_tensor(np.stack([s.probe.clip.rest[~s.probe.clip.pinned] for s in samples]),device='cuda').float()
        self.limit=(rest[:,self.edges[0]]-rest[:,self.edges[1]]).square().sum(-1)*16
        self.history=Rollout(net,rest)
        self.sel=torch.arange(b,device='cuda')
        self.contributed=0
        assert torch.equal(self.idx,torch.arange(n,device='cuda'))
        self.local=Operator(be,self.owners,n,net.training)
        self.damp=os.getenv("DAMP","1")=="1"
        self.raw_score=net.training and os.getenv("SCORING","damped")=="raw"
        self.coeff=rest.new_ones(b)
        if self.raw_score:
            from branch import Backup
            self.branch=Backup(samples)

        self.fast = net.training and n < 10000 and os.getenv("NEDO_PERF","1")=="1"
        self.host_sel = torch.empty(b,dtype=torch.int64,pin_memory=True)
        # A full batch selects every world once, with a fresh CPU permutation.
        # Large meshes have no repeatable pipeline speedup. Keep their old schedule.
        if self.fast:
            self.packed_rhs = torch.empty((b,*self.rhs[0].shape),device=self.rhs[0].device,dtype=self.rhs[0].dtype)
            for j,o in enumerate(self.owners):
                self.rhs[j]=self.packed_rhs[j]
                be.outputs[o]=self.rhs[j]
        if net.training and os.getenv("NEDO_ROW_SCAN","1")=="1":
            from row_layout import install
            for owner in self.owners:install(owner)
        if net.training and os.getenv('NEDO_RESET_GRAPH','1')=='1':
            for owner in self.owners:owner._capture_resets=True
        self.predictors={o:AdaptiveTrial(o,self.local.contacts[o],s.probe.world)
                         for o,s in zip(self.owners,samples,strict=True)}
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
                    with torch.cuda.stream(torch.cuda.ExternalStream(st.cuda_stream)):
                        fn(o)
            fn(self.owners[-1])
            for st in self.streams:caller.wait_stream(st)
    def prepare(self,ids,cold):
        todo={self.owners[i] for i in ids}
        fresh={self.owners[i] for i in cold}
        def run(o):
            if o not in todo:return
            reset=o in fresh
            def init():
                self.prepare_owner(o,reset)
            if self.warm:
                launch(o,'prepare_cold' if reset else 'prepare_warm',init)
            else:
                init()
        self.stage(run)
        self.history.reset(ids)
    def prepare_owner(self,o,cold):
        self.predictors[o].initialize(cold)
        self.backend.evaluate_native(o,first=1,refresh=False)
        self.local.refresh([o])
    def commit_owner(self,o):
        self.predictors[o].remember()
        o.commit_frame()
    def force(self):
        if self.fast:
            return self.packed_rhs[:,:self.n].index_select(0,self.sel)
        return torch.stack(self.rhs).index_select(0,self.sel).index_select(1,self.idx)
    def valid(self,rhs):
        return (torch.stack(self.status).index_select(0,self.sel)==0)&(torch.stack(self.diag).index_select(0,self.sel)==0).all(1)&torch.isfinite(rhs).flatten(1).all(1)
    def start_trial(self,train):
        be=self.backend
        sel=self.sel
        pre=self.force()
        good=self.valid(pre)
        diag=self.local.linearize(self)
        if self.net.sensitivity:
            extra=add_sensitivity(self,diag)
            if self.warm==0 and train:
                print('K / D percentiles',torch.quantile((extra/diag.mean(-1,keepdim=True)).flatten(),diag.new_tensor([.5,.9,.99,.999,1.])).tolist(),flush=True)
            diag=diag+extra
        good=good & ((diag>0) & torch.isfinite(diag)).flatten(1).all(1)
        valid=good[:,None,None]
        dx,hn=self.history.predict(torch.where(valid,pre,0.),torch.where(valid,diag,1.),self.graph,sel)
        with torch.no_grad():
            ok=good & torch.isfinite(dx).flatten(1).all(1)
            delta=dx.new_zeros((len(self.samples),self.n,3)).index_copy_(0,sel,torch.where(ok[:,None,None],dx,0))
            full=delta.new_zeros((len(self.samples),len(be.trials[0]),3)).index_copy_(1,self.idx,delta)
            enabled=ok.new_zeros(len(self.samples)).index_copy_(0,sel,ok)
            actual,alpha=minres_step.propose(self,full)
            ok=ok & torch.isfinite(alpha)
            enabled.index_copy_(0,sel,ok)
            self.need_shadow=((alpha<1)&ok).any()
        self.inputs=(pre,dx,hn,ok,full,actual,enabled,alpha)

    @torch.no_grad()
    def shadow_trial(self):
        pre,dx,hn,ok,full,actual,enabled,alpha=self.inputs
        rawpost,self.raw_scored=minres_step.transition(self,full,enabled & (self.coeff<1),True,shadow=True)
        self.raw_valid=ok & self.valid(rawpost)

    def trial_geometry_ok(self):
        # A single torn patch can be invisible to the frame-wide 5% check.
        x=torch.stack([t[:self.n] for t in self.backend.trials])
        diff=x.index_select(1,self.edges[0])-x.index_select(1,self.edges[1])
        return torch.isfinite(x).flatten(1).all(1) & (diff.square().sum(-1)<=self.limit).all(1)

    def finish_trial(self,train):
        pre,dx,hn,ok,full,actual,enabled,alpha=self.inputs
        sel=self.sel
        with torch.no_grad():
            post,scored=minres_step.transition(self,actual,enabled,train)
            ok=ok & self.valid(post)
            geometry=self.trial_geometry_ok().index_select(0,sel)
            geom_failed=ok & ~geometry
            ok=ok & geometry
            eligible=ok
            if self.raw_score and train:
                reduced=alpha<1
                eligible=ok & (~reduced|self.raw_valid)
                scored=tuple(torch.where(reduced if a.ndim==1 else reduced[:,None,None],a,b)
                              for a,b in zip(self.raw_scored,scored,strict=True))
            if train:
                q,g,balance,normal,tangent,residual=scored
                if not self.raw_score:g.mul_(alpha[:,None,None])
                eligible=eligible & torch.isfinite(g).flatten(1).all(1) & torch.isfinite(q)
            hn=(hn[0],actual.index_select(0,sel)[:,:self.n],*hn[2:])
            self.history.accept(sel,hn)
            rms=post.square().mean((1,2)).sqrt()
            if train:
                g=torch.where(eligible[:,None,None],g,0.)
                self.scored_peak_mm=torch.where(eligible,actual[:,:self.n].abs().amax((1,2)).index_select(0,sel),0.).amax()*1000
                self.contact_objective=torch.where(eligible,q,0.)
                values=torch.stack([q,balance,normal,tangent,residual.square().mean((1,2)).sqrt()],1)
                self.diagnostics.copy_(torch.where(eligible[:,None],values,0.).sum(0))
        if train:
            torch._foreach_zero_([p.grad for p in self.params])
            grads=[p.grad for p in self.params]
            torch.autograd.backward(dx,g,inputs=self.params)
            finite=_grads_finite_tensor(grads)
        else:finite=ok.new_ones(())
        self.result=torch.cat([ok.float(),finite.float().view(1),eligible.float().sum().view(1),rms,pre.square().mean((1,2)).sqrt(),alpha,eligible.float(),geom_failed.float()])
    def step(self,train):
        self.start_trial(train)
        if self.raw_score and train:self.shadow_trial()
        self.finish_trial(train)
    def split_graph(self):
        if self.capture is None:
            self.capture=[]
            stream=torch.cuda.Stream()
            for fn in (lambda:self.start_trial(True),self.shadow_trial,lambda:self.finish_trial(True)):
                g=torch.cuda.CUDAGraph()
                with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
                    fn()
                self.capture.append(g)
        self.capture[0].replay()
        if bool(self.need_shadow):self.capture[1].replay()
        self.capture[2].replay()
    def run(self,selected,train=True):
        # The previous result.tolist() fences reuse of this tiny pinned buffer.
        self.host_sel.copy_(torch.as_tensor(selected,dtype=torch.long))
        self.sel.copy_(self.host_sel,non_blocking=True)
        if self.warm<2:
            self.step(train); self.warm+=1
        elif self.raw_score and train:self.split_graph()
        else:
            if self.capture is None:
                self.capture=torch.cuda.CUDAGraph()
                stream=torch.cuda.Stream()
                with gpu._suspend_capture_gc(),torch.cuda.graph(self.capture,stream=stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
                    self.step(train)
            self.capture.replay()
        a=self.result.tolist();b=self.b
        self.contributed=int(a[b+1])
        self.last_alpha=a[3*b+2:4*b+2]
        self.last_score_ok=a[4*b+2:5*b+2]
        self.last_geometry_failed=a[5*b+2:]
        return a[:b],bool(a[b]),a[b+2:2*b+2],a[2*b+2:3*b+2]
    def commit(self,ids):
        done={self.owners[i] for i in ids}
        self.stage(lambda o:launch(o,'commit',lambda:self.commit_owner(o)) if o in done else None)
        x=torch.stack([self.backend.trials[i] for i in ids]).index_select(1,self.idx)
        diff=x[:,self.edges[0]]-x[:,self.edges[1]]
        return ((torch.stack([self.status[i] for i in ids])==0)&torch.isfinite(x).flatten(1).all(1)&((diff.square().sum(-1)>self.limit[ids]).float().mean(1)<=.05)).tolist()

class Pool:
    def __init__(self,config,network,device,generator,*,saved=None,step=0):
        self.net=network; self.cfg=config.train; self.gen=generator; self.step=step
        d=Path(os.environ['NEDO_DATASET']).resolve()
        roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
        self.sampler=RecordedRolloutSampler(roots,split='train',seed=config.seed,online_physics=True,quadratic=getattr(Operator,'requires_full_refresh',False))
        self.dataset=[p for group in self.sampler.catalog.values() for p in group]
        self.resets=0;self.pending=set();self.queue=[];self.rng=random.Random(config.seed)
        if saved:
            self.resets=saved['resets'];self.queue=saved['queue'];self.rng.setstate(saved['shuffle']);self.sampler.rng.setstate(saved['sampler'])
        self.world=None
        # A checkpoint preserves the queue but not the live simulation worlds.
        # Restore the current topology until its scheduled rotation.
        if saved:
            self.queue.append(saved["source"])
        self.rotate()
        if saved and saved['source']==self.source:
            self.until=saved.get("until",10200+2400*((step-10200)//2400+1) if step>=10200 else 600*(step//600+1))
        network.pool=self
    def checkpoint(self):
        return dict(resets=self.resets,queue=self.queue,shuffle=self.rng.getstate(),sampler=self.sampler.rng.getstate(),source=self.source,until=self.until,cold_restart=True)
    def initialize(self,s):
        cfg=self.cfg
        available=[k for k in horizons(cfg,self.step) if sum(getattr(t,'horizon',0)==k for t in self.episodes if t is not s)<cfg.horizon_caps.get(k,cfg.pool_size)]
        s.horizon=available[int(torch.randint(len(available),(),generator=self.gen))]
        s.budget=cfg.iteration_budgets[int(torch.randint(len(cfg.iteration_budgets),(),generator=self.gen))]
        s.remaining=s.budget;s.recorded_window_length=1;s.can_continue=False
    def rotate(self):
        import time
        started=time.monotonic()
        torch.cuda.synchronize()
        if self.world is not None:
            self.world=None;self.episodes=[];self.sampler.area=None;gc.collect();torch.cuda.empty_cache()
        for _ in range(32):
            if not self.queue:
                self.queue=sorted(self.sampler.catalog);self.rng.shuffle(self.queue)
            self.source=self.queue.pop()
            area=self.sampler.area=Area()
            try:
                with gpu._suspend_capture_gc(),area:
                    self.episodes=self.sampler.sample_batch(self.source,batch_size=self.cfg.pool_size,max_attempts=32)
                    self.world=WorldBatch(self.episodes,self.net,self.cfg.batch_size)
                break
            except SampleExhausted:
                torch.cuda.synchronize();gc.collect()
        else:raise RuntimeError('no valid worlds')
        for s in self.episodes:self.initialize(s)
        self.world.prepare(range(len(self.episodes)),list(range(len(self.episodes))))
        self.pending.clear()
        self.until=self.step+(600 if self.step<10000 else 2400)
        used=(torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])/2**30
        if self.net.training:
            import subprocess
            rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                                          '--format=csv,noheader,nounits'],text=True)
            usage=[int(mib) for pid,mib in (row.split(',') for row in rows.splitlines()) if int(pid)==os.getpid()]
            if len(usage)!=1:raise RuntimeError('Cannot verify training process GPU memory')
            used=usage[0]/1024
        print('pool',self.step,self.source,self.world.n,round(used,2),'reused',self.world.reused,'build_s',round(time.monotonic()-started,3),flush=True)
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
        return dict(backprop_fraction=count/b,backprop_samples=self.used,merit=e/denom,natural_increment_J=d/denom,soc_J=(n+v)/denom,soc_scalar_J=n/denom,soc_vector_J=v/denom,balance_rms=r/denom,source=self.source,post_fb_rhs_rms_median=float(np.median(rms)) if rms else None,
                    post_fb_rhs_rms_p90=float(np.percentile(rms,90)) if rms else None,accepted_fraction=a/b,descent_fraction=c/b,
                    grad_norm=float(torch.stack(torch._foreach_norm([p.grad for p in self.pool.net.parameters()])).norm()),
                    memory_gib=round((torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])/2**30,2))
