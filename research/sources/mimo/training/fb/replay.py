"""Evaluate actual vertex-head inference with fresh states on the frozen validation panel."""
import gc, json, sys, time, math
from pathlib import Path
start=time.perf_counter()
import torch
from training.fb.dt_encoding import checkpoint_encoding
from training.fb.yielding import pause_if_requested
from enjade.common import runtime as gpu
from training.distill_smcg import sample_at, CompiledNetwork, make_curvature_head, RecordedRolloutSampler
from training.fb.train import prepare_corrections, CompiledNetwork

root = Path.cwd()
state = torch.load(root/'checkpoint.pt', map_location='cpu', weights_only=False)
step = state['step']
assert state['config']['temporal'] == 'm3' and state['config']['mimo_rank']==4
folder = root/'fixed47'/str(step)
folder.mkdir(exist_ok=True)
models = {}
if '--initial' in sys.argv:
    for t in range(20000,step,20000):
        models[str(t)] = torch.load(root/f'step-{t}.pt',map_location='cpu',weights_only=False)
models['raw'] = state
if 'ema' in state:
    models['ema'] = state['ema']
torch.manual_seed(42)
torch.set_float32_matmul_precision('high')
sampler=RecordedRolloutSampler([Path(x) for x in state['config']['recorded_root']],split='val',seed=42,quadratic=True)
net=CompiledNetwork(bf16=True,scale_head=False)
net.dt_encoding=checkpoint_encoding(state)
net.smcg_supervision='vertex'
net.smcg_raw_basis=state['config'].get('smcg_raw_basis',False)
net.original.requires_grad_(False)
head=make_curvature_head('vertex',net.original.width).cuda()
head.requires_grad_(False)
head.predict=torch.compile(head.solve,fullgraph=True,dynamic=True)
panel=list(map(json.loads,(root/'fixed47/panel.jsonl').open()))
assert len({(r['source'],r['path'],r['frame']) for r in panel})==len(panel)==47
if '--smoke' in sys.argv: panel=[panel[0],panel[9],panel[12]]

def device_models(weights):
    return {name:tuple({k:v.to("cuda") for k,v in state[field].items()}
                       for field in ("network","curvature_head")) for name,state in weights.items()}


from contextlib import ExitStack
from statistics import median
# Invert the loops: consume every queued checkpoint before releasing a frame.
# Only the parameters change in place. prepare() cold-seeds every replay.
jobs={step:models}
for n in dict.fromkeys(int(x.split("=",1)[1]) for x in sys.argv if x.startswith("--compare=")):
    if n in jobs: continue
    ref=torch.load(root/f'step-{n}.pt',map_location='cpu',weights_only=False)
    assert checkpoint_encoding(ref)==net.dt_encoding
    assert ref['step']==n and ref['config']['recorded_root']==state['config']['recorded_root']
    jobs[n]={'raw':ref}
    if 'ema' in ref: jobs[n]['ema']=ref['ema']
primary=step
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)), ExitStack() as stack:
    queue=[]
    timings={}
    initials={}
    for n,weights in jobs.items():
        dest=root/'fixed47'/str(n)
        if '--benchmark' in sys.argv: dest=root/'rounds'/'frame-major'/str(n)
        elif (dest/'scores.json').exists(): dest=dest/'comparison'
        dest.mkdir(exist_ok=True,parents=True)
        f=stack.enter_context((dest/'replay.tmp').open('w',buffering=1))
        order=list(weights)+list(reversed(weights))+list(weights)
        queue.append((n,dest,device_models(weights),order,f))
        timings[n]=0.
        initials[n]={}
    loaded=None
    for i,row in enumerate(panel):
        sample=sample_at(sampler,row['source'],Path(row['path']),row['frame'],False)
        assert sample.check['status']==0
        run,stage=prepare_corrections(sample,net,None,None,native_fb=True,smcg_exact=False,full_graph=True,projection_head=head)
        for step,dest,device,order,f in queue:
            initial=initials[step]
            t=time.perf_counter()
            for j,name in enumerate(order):
                pause_if_requested(torch.cuda.synchronize)
                if loaded!=(step,name):
                    a,b=device[name]
                    net.original.load_state_dict(a)
                    head.load_state_dict(b)
                    loaded=(step,name)
                sample.probe.prepare(row['frame'])
                m={}
                valid,_=run(sample,50,diagnostics=m)
                value=m['final_rms'][0]
                ok=sample.can_continue and valid==50 and value is not None and math.isfinite(value)
                initial.setdefault(i,[]).append(m['initial_rms'][0])
                print(json.dumps(dict(index=i,source=row['source'],step=int(name) if name.isdigit() else step,
                    model=name,rep=order[:j].count(name),valid=bool(ok),final=value if ok else None,
                    curve={k:v[0] for k,v in m['rms_curve'].items()},initial=m['initial_rms'][0])),file=f)
            timings[step]+=time.perf_counter()-t
        del sample,run,stage
        gc.collect(2 if (i+1)%10==0 else 0)
    torch.cuda.synchronize()
elapsed=time.perf_counter()-start
for n,dest,device,order,f in queue:
    drift=max(abs(median(initials[primary][i])-median(initials[n][i]))/max(1e-12,median(initials[primary][i])) for i in range(len(panel)))
    report=dict(step=n,replay_s=timings[n],total_process_s=elapsed,builds=len(panel) if n==primary else 0,
                initial_rms_max_relative_difference=drift)
    (dest/'timing.json').write_text(json.dumps(report))
    (dest/'replay.tmp').replace(dest/'replay.jsonl')
    print(report,flush=True)
