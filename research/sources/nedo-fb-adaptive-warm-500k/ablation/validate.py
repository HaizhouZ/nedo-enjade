"""Reuse the fixed held-out frames, restoring the cold world before each model.
The network runs the real dual-state FB evaluation path, one trial per round."""
import os,json,math,gc,time,sys,hashlib
from pathlib import Path
from dataclasses import asdict
import fb,torch,numpy as np
from fixed_sampler import advance_recorded_frame
from training.clothtransformer_online import SampleExhausted
here=Path(__file__).resolve().parent
class Measure(fb.WorldBatch):
    def step(self,train):
        assert not train
        prev=self.hist.log_scale.clone()
        super().step(False)
        q,g,d,a,b,r=self.local.score(self,self.force())
        norm=lambda t:t.square().sum(-1).mean().sqrt()
        u=self.hist.last_update
        self.metrics=torch.stack([self.result[0],norm(r),r.sum(1).norm(),q[0],d[0],a[0]+b[0],
                            u.norm(dim=-1).amax()*1e3,(self.hist.log_scale-prev).exp().amax(),
                            self.hist.log_scale.exp().amax()*1e3,norm(self.force())])
def frame(w):
    rows=[]
    for k in range(1,16):
        if w.capture is None:w.run([0],train=False)
        else:w.capture.replay()
        stats=w.metrics.tolist()
        ok=bool(stats[0]) and all(math.isfinite(v) for v in stats)
        if ok: rows.append(dict(outer=k,valid=True,**dict(zip(['force','net','loss','quad','soc','peak_mm','gain','scale_mm','rhs'],stats[1:]))))
        else:
            rows.append(dict(outer=k,valid=False));break
    return rows
def output(name,obj):
    p=here/name
    p.with_suffix('.tmp').write_text(json.dumps(obj,allow_nan=False))
    p.with_suffix('.tmp').replace(p)
@torch.no_grad()
def evaluate(lo,hi,tag,arms):
    ds=Path(os.environ['NEDO_DATASET'])
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    sm=fb.RecordedRolloutSampler([ds/k for k in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=cfg.seed,online_physics=True,quadratic=True)
    inputs=[('seed',150000,here.parent/'run/weights_150000.pt')]
    for arm in arms:
        for f in sorted((here/arm).glob('weights_*.pt')):
            step=int(f.stem.split('_')[1])
            if lo<=step<=hi:inputs.append((arm,step,f))
    if tag=='first':inputs.append(('check',250000,here.parent/'run/weights_250000.pt'))
    nets={(arm,j):torch.load(f,weights_only=True,map_location='cpu')['network'] for arm,j,f in inputs}
    print('models',list(nets),flush=True)
    baseline=json.loads((here.parent/'run/val_150000.json').read_text())
    fixed={r['family']:(r['clip'],r['frame']) for r in baseline['records'] if r['outer']==1}
    assert len(fixed)==9
    result=[]
    for family in sorted(sm.catalog):
        area=sm.area=fb.Area()
        with area:
            try:sample=sm.sample_batch(family,batch_size=1,max_attempts=32)[0]
            except SampleExhausted:
                assert family not in fixed
                continue
            w=Measure([sample],net,1)
        f=sample.check['frame'];pr=sample.probe
        assert (str(sample.clip),f)==fixed[family]
        initial=None
        for (arm,step),netstate in nets.items():
            net.load_state_dict(netstate)
            pr.prepare(f)
            w.prepare([0],[0])
            x=w.backend.trials[0].clone()
            if initial is None:initial=x
            assert torch.equal(x,initial)
            assert not w.hist.last_update.count_nonzero().item() and not w.hist.last_gradient.count_nonzero().item()
            cold=frame(w)
            commit=bool(cold[-1]['valid'] and w.commit([0])[0])
            warm=[]
            if commit and f+1 in pr.clip.frames:
                sample.can_continue=True
                advance_recorded_frame(sample,f+1)
                if sample.recorded_upload.status.item()==0:
                    w.prepare([0],[])
                    warm=frame(w)
            result.append(dict(arm=arm,step=step,family=family,clip=str(sample.clip),first=f,commit=commit,cold=cold,warm=warm))
            if family=='obstacle':
                print('obstacle',arm,step,cold[-1].get('force'),commit,flush=True)
        print('family',family,'done',flush=True)
        output(tag+'.json',result)
        torch.cuda.synchronize()
        del w,sample,pr,x,initial
        gc.collect()
    assert len(result)==9*len(nets)
    print('PASS',tag,len(result),flush=True)
if __name__=='__main__':
    gc.collect();gc.freeze()
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        evaluate(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4:] or ['base','stable','inward'])
