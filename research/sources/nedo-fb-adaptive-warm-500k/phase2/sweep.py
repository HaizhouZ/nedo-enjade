"""Paired alternating CUDA graph replays with fixed network weights. No optimizer."""
import sys,os,time,json,gc,statistics
from pathlib import Path
from dataclasses import asdict
import fb,torch
from training.triton_layer_norm import fuse_layer_norms

def test(family):
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    d=Path(os.environ['NEDO_DATASET'])
    sm=fb.RecordedRolloutSampler([d/x for x in (d/'recorded_roots.txt').read_text().splitlines()],split='train',seed=317,online_physics=True,quadratic=True)
    sm.area=fb.Area()
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train()
    net.load_state_dict(torch.load('run/weights_180000.pt',map_location='cpu',weights_only=True)['network'])
    ids=list(range(8))
    with sm.area:
        batch=sm.sample_batch(family,batch_size=8,max_attempts=32)
        w=fb.WorldBatch(batch,net,8)
    snap=sm.rng.getstate()
    def init():
        sm.rng.setstate(snap)
        sm.reseed(batch,w.stage,continuous=False)
        w.prepare(ids,ids)
        w.sel.copy_(torch.arange(8,device='cuda'))
    graphs={}
    for name in sys.argv[2:]:
        w.switch='fixed' not in name
        if 'ln' in name:
            fuse_layer_norms(net)
        init()
        w.capture=None
        w.warm=0
        for k in range(3):w.run(ids)
        graphs[name]=(w.capture,w.result)
    refs={}
    for turn in range(int(os.getenv("TURNS","6"))):
        for key in (list(graphs) if turn%2==0 else list(graphs)[::-1]):
            gr,r=graphs[key]
            init()
            events=[torch.cuda.Event(enable_timing=True) for i in range(13)]
            for i in range(12):
                events[i].record();gr.replay()
                if i==0 and turn==0:
                    refs[key]=(w.hist.last_update.clone(),torch.cat([p.grad.flatten() for p in net.parameters()]).clone())
            events[-1].record()
            events[-1].synchronize()
            dt=[events[i].elapsed_time(events[i+1]) for i in range(12)]
            print(json.dumps(dict(family=family,key=key,turn=turn,ms=dt,valid=int(r[:8].sum().item()),finite=bool(r[8].item()))),flush=True)
    ref=next(iter(refs.values()))
    for k,pair in refs.items():
        print('compare',family,k,[(a-b).norm().item()/a.norm().clamp_min(1e-10).item() for a,b in zip(ref,pair)],flush=True)
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    test(sys.argv[1])
