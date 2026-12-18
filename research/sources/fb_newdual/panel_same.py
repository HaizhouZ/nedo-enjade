from evaluate import *
from fb import Area,RecordedRolloutSampler
import gc
OUT=Path('eval380')
OUT.mkdir(exist_ok=True)
FULL=True
def weights(key):
    return Path('../official_fb/train/weights_380000.pt' if key=='baseline' else 'train/weights_380000.pt')

@torch.no_grad()
def run():
    d=next(Path('../..').glob('publish.*/dataset')).resolve()
    roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
    sampler=RecordedRolloutSampler(roots,split='val',seed=318,online_physics=True)
    net=LearnedOptimizer().cuda().eval()
    samples=[]
    for i,src in enumerate(sorted(sampler.catalog)):
        pause_if_requested(torch.cuda.synchronize)
        sampler.area=Area()
        with sampler.area:
            batch=sampler.sample_batch(src,batch_size=3,max_attempts=32,order_seed=318+i)
            state=WorldBatch(batch,net,3)
        for key in globals().get('EVAL_KEYS',['baseline','newdual']):
            state.use_secant=key=='newdual'
            state.capture=None;state.warm=0
            net.load_state_dict(torch.load(weights(key),map_location='cpu',weights_only=True)['network'])
            for s in batch:s.probe.prepare(s.check['frame'])
            state.prepare([0,1,2],[0,1,2])
            rs=[]
            for j in range(200 if FULL else 100):
                pause_if_requested(torch.cuda.synchronize)
                ok,_,post,pre=state.run([0,1,2],train=False)
                if not j:
                    active=[True]*3
                    rs.append(pre)
                active=[x and bool(y) for x,y in zip(active,ok)]
                rs.append([v if valid else None for v,valid in zip(post,active)])
                if not any(active):break
            if key=='baseline':start=rs[0]
            else:np.testing.assert_allclose(start,rs[0],rtol=.0001,atol=1e-6)
            for s,r in zip(batch,zip(*rs)):
                samples.append(dict(src=src,path=str(s.recorded_path),frame=int(s.check['frame']),model=key,curve=r))
        torch.cuda.synchronize()
        print(src,active,flush=True)
        (OUT/'panel_same.json').write_text(json.dumps(samples,allow_nan=False))
        del state,s,batch
        gc.collect()
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run()
