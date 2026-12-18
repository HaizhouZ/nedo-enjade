from replay import *
from fixed_sampler import advance_recorded_frame
from enjade.common.fields import Field
D=Path("cause")
def network():return fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
def ck(name):
    a,n=name.split('_')
    return torch.load((Path('run') if a=='run' else Path('ablation')/a)/('weights_'+n+'.pt'),map_location='cpu',weights_only=True)['network']
def start():
    sm=fb.RecordedRolloutSampler([ds/x for x in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=317,online_physics=True,quadratic=True)
    v=json.loads((here/'rng.json').read_text());sm.rng.setstate((v[0],tuple(v[1]),v[2]))
    net=network()
    area=sm.area=fb.Area()
    with area:
        s=sm.sample_batch('obstacle',batch_size=1,max_attempts=32)[0]
        w=fb.WorldBatch([s],net,1)
    assert s.check['frame']==3 and str(s.clip)=='obstacle/obstacle-0000-r.npz'
    return sm,s,w
def arr(t):return t.flatten().tolist()
def trial_info(w):
    o=w.owners[0];op=w.local.contacts[o];n=w.n
    x=op.x[:n]
    h=int(op.i[0,Field.collision_thickness])
    table=op.plane[0].reshape(-1,22)[0];gap=x@table[:3]-table[3]-op.s[0,h:h+n]
    return dict(ground_min_mm=float(x[:,2].min()*1000),below_zero=int((x[:,2]<0).sum()),gap_min_mm=float(gap.min()*1000),gapneg=int((gap<0).sum()),force0=norm(op.rhs[:n]),rhs0=norm(w.force()),initial_scale_mm=arr(1000*w.hist.log_scale.exp()),vmin=float(w.predictors[o].velocity.min()),pos=digest(x),target=digest(op.free.target))
def series(w,m=15):
    rows=[];o=w.owners[0];op=w.local.contacts[o]
    for i in range(m):
        prev=w.hist.log_scale.clone()
        b=w.force().clone()
        w.step(False)
        l,g,q,a,c,r=w.local.score(w,w.force())
        if not bool(w.result[0]) or not bool(torch.isfinite(l).all()):break
        d=w.hist.last_update
        bd=float((b*d).sum());dad=2*(float(q)+bd)
        rows.append(dict(k=i+1,force=norm(r),rhs=norm(w.force()),q=float(q),soc=float(a+c),slope=float((g*d).sum()),bd=bd,dad=dad,alpha=bd/dad if dad!=0 else None,pre=norm(b),gain=arr((w.hist.log_scale-prev).exp()),scale=arr(w.hist.log_scale.exp()*1000),peak=float(d.norm(dim=-1).max()*1000),rms=norm(d)*1000))
    return rows
def run(s,w,rate,edit=None):
    s.check['frame']=3;s.can_continue=False;pr=s.probe;pr.clip.velocity_rate=rate
    pr.prepare(3);w.prepare([0],[0])
    w.sel.fill_(0)
    rec=dict(rate=rate)
    for f in [3,4]:
        if f==4:
            s.can_continue=True
            advance_recorded_frame(s,4)
            if sample_error(s):break
            s.check['frame']=4;w.prepare([0],[])
        if edit:edit(f)
        info=trial_info(w);steps=series(w)
        commit=bool(len(steps)==15 and w.commit([0])[0])
        rec[str(f)]=dict(**info,steps=steps,commit=commit)
        if not commit:break
    return rec
def sample_error(s):return bool(s.recorded_upload.status.item())
def save(name,rows):
    (D/(name+'.json')).write_text(json.dumps(rows,allow_nan=False))
def summary(r):
    return ' '.join(('%.4g%s'%(v['steps'][-1]['force'],'' if v['commit'] else '!')) if (v:=r.get(f,{})).get('steps') else '-' for f in ('3','4'))
@torch.no_grad()
def main():
    sm,s,w=start();v=s.probe.clip.velocity_rate
    print('file',s.recorded_path,'rate',v,'nx',w.n)
    result=[]
    for name in ['run_250000','inward_154200','inward_152400','base_154200','run_270000','run_150000','inward_156600','run_200000','run_230000','run_240000','run_260000','base_151200','base_153600']:
        w.net.load_state_dict(ck(name))
        for rate in [v,1.,2.,4.,6.,8.]:
            r=run(s,w,rate);r['name']=name; result.append(r)
            print(name,round(rate,3),*[round(r["3"][k],4)for k in ['vmin','ground_min_mm','below_zero','gap_min_mm','rhs0']],summary(r),flush=True)
        save('rates',result)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
