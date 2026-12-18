"""Read-only controls on log-scale retention. Independent of model selection metrics."""
from pathlib import Path
from dataclasses import replace
import sys,math,torch,json
from training.nedo_fb import rotate,fb
from trace_proposals import Trace
orig=rotate.load_eval
orig_run=fb.WorldBatch.run
step=int(sys.argv[1])
frames=int(sys.argv[2])
weights=Path('jobs/reg/run')/f'weights_{step:06}.pt'
assets=Path('../nedo-fb-natural-schur-soc-500k/run/rotation')
for arg in sys.argv[3:]:
    rho=float(arg)
    path=Path(f'jobs/reg/diagnostics/{step:06}_rho{arg}_{frames}.json')
    path.parent.mkdir(exist_ok=True)
    if path.exists():continue
    def load(w):
        net,k=orig(w)
        net.cfg=replace(net.cfg,retention=rho)
        return net,k
    rotate.load_eval=load
    trace=None
    def run(self,*args,**kwargs):
        global trace
        if trace is None:
            trace=Trace(self.net,self,weights)
            trace.out=path.with_suffix('.csv')
        y=orig_run(self,*args,**kwargs)
        n=len(trace.rows)
        trace.add(601+n//15,n%15+1,bool(y[0][0]))
        return y
    fb.WorldBatch.run=run
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        try:rotate.rotate(weights,path,assets,frames)
        except RuntimeError as ex:
            if not path.exists():raise
    info=json.loads(path.read_text())
    info.update(intervention=dict(retention=rho),protocol=replace(fb.CONFIG,retention=rho).metadata())
    path.write_text(json.dumps(info))
    trace.save()
    print('rho',rho,'frames',sum(r['valid'] for r in info['records']),flush=True)
    trace=None
    import gc
    gc.collect()
