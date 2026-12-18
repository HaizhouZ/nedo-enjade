"""Extend original validation starts for at most 8 consecutive trial timesteps."""
from validate import *
@torch.no_grad()
def window():
    ds=Path(os.environ['NEDO_DATASET'])
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    sm=fb.RecordedRolloutSampler([ds/k for k in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=cfg.seed,online_physics=True,quadratic=True)
    fixed={r['family']:(r['clip'],r['first']) for r in json.loads((here/'first.json').read_text()) if r['arm']=='seed'}
    cases={'seed':here.parent/'run/weights_150000.pt', **{k:here/k/'weights_156600.pt' for k in ('base','stable','inward')}}
    models={k:torch.load(p,weights_only=True,map_location='cpu')['network'] for k,p in cases.items()}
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
        count=1
        while count<8 and f+count in pr.clip.frames:count+=1
        for arm,weights in models.items():
            net.load_state_dict(weights)
            sample.check['frame']=f
            sample.can_continue=False
            pr.prepare(f)
            w.prepare([0],[0])
            frames=[]
            for i in range(count):
                if i:
                    sample.can_continue=True
                    advance_recorded_frame(sample,f+i)
                    if sample.recorded_upload.status.item()!=0:break
                    sample.check['frame']=f+i
                    w.prepare([0],[])
                rows=frame(w)
                commit=bool(rows[-1]['valid'] and w.commit([0])[0])
                frames.append(dict(frame=f+i,commit=commit,steps=rows))
                if not commit:break
            c=sum(t['commit'] for t in frames)
            peak=max((t['steps'][-1].get('force',0.) for t in frames),default=0.)
            print(family,arm,c,count,'peak',round(peak,6),flush=True)
            result.append(dict(family=family,clip=sample.clip,arm=arm,frames=frames,available=count,commits=c))
        output('window.json',result)
        torch.cuda.synchronize()
        del w,pr,sample
        gc.collect()
    assert len(result)==36
if __name__=='__main__':
    gc.collect();gc.freeze()
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):window()
