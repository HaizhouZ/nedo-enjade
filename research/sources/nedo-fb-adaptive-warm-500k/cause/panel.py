from probe import *
from validate import Measure,frame
@torch.no_grad()
def panel():
    sm=fb.RecordedRolloutSampler([ds/x for x in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=317,online_physics=True,quadratic=True)
    net=network()
    names=['run_'+str(k) for k in range(150000,270001,10000)]+['inward_'+p.stem.split('_')[1] for p in sorted(Path('ablation/inward').glob('weights_*.pt'))]
    models={name:ck(name) for name in names}
    fixed={r['family']:(r['clip'],r['first']) for r in json.load(open('ablation/first.json')) if r['arm']=='seed'}
    rows=[]
    for family in sorted(sm.catalog):
        area=sm.area=fb.Area()
        with area:
            try:s=sm.sample_batch(family,batch_size=1,max_attempts=32)[0]
            except SampleExhausted:
                assert family not in fixed
                continue
            w=Measure([s],net,1)
        f=s.check['frame'];pr=s.probe
        assert (str(s.clip),f)==fixed[family]
        original=pr.clip.velocity_rate
        for i,name in enumerate(names):
            net.load_state_dict(models[name])
            sub=[('retimed',original),('recorded',1.)]
            for tag,rate in sub[::(1 if i%2==0 else -1)]:
                s.check['frame']=f;s.can_continue=False
                pr.clip.velocity_rate=rate;pr.prepare(f);w.prepare([0],[0])
                first=frame(w)
                c=bool(first[-1]['valid'] and w.commit([0])[0])
                nxt=[];c2=False
                if c:
                    s.can_continue=True;advance_recorded_frame(s,f+1)
                    if not sample_error(s):
                        s.check['frame']=f+1;w.prepare([0],[])
                        nxt=frame(w)
                        c2=bool(nxt[-1]['valid'] and w.commit([0])[0])
                rows.append(dict(name=name,family=family,path=str(s.recorded_path),tag=tag,rate=rate,f=f,first=first,second=nxt,c=c,c2=c2))
        save('panel',rows)
        print(family,original,[(t,sum(r['c']for r in rows if r['family']==family and r['tag']==t),sum(r['c2']for r in rows if r['family']==family and r['tag']==t)) for t in ('retimed','recorded')],flush=True)
        torch.cuda.synchronize();del w,s,pr;gc.collect()
if __name__=='__main__':
    gc.collect();gc.freeze()
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):panel()
