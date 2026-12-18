"""Central difference on the same trial with geometry frozen, varying dual recovery."""
import torch,math,json,gc
from replay import fb,ds,here,cfg,asdict
@torch.no_grad()
def run():
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    weights=torch.load('run/weights_250000.pt',map_location='cpu',weights_only=True)['network']
    net.load_state_dict(weights)
    sm=fb.RecordedRolloutSampler([ds/x for x in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=317,online_physics=True,quadratic=True)
    a=json.load(open(here/'rng.json'));sm.rng.setstate((a[0],tuple(a[1]),a[2]))
    area=sm.area=fb.Area()
    with area:
        sample=sm.sample_batch('obstacle',batch_size=1,max_attempts=32)[0]
        w=fb.WorldBatch([sample],net,1)
    assert sample.check['frame']==3 and str(sample.clip)=='obstacle/obstacle-0000-r.npz'
    w.prepare([0],[0])
    o=w.owners[0];op=w.local.contacts[o];l=w.local
    for k in range(7):w.step(False)
    arrays=[op.x,op.i,op.s,*op.inputs,*op.plane]
    def snap():return [t.clone() for t in arrays]
    def load(vals):
        for x,y in zip(arrays,vals):x.copy_(y)
    before={}
    original=l.recover
    def save(full):
        before['state']=snap();before['d']=full.clone()
        original(full)
    l.recover=save
    w.step(False)
    q,g,quad,c1,c2,r=l.score(w,w.force());g=g.clone()
    after=snap()
    d=before['d']
    lq,lgr,ok=l.frozen[o]
    slope=(lgr.double()*d[0,:w.n]).sum().item()
    socgrad=(g[0].double()-lgr.double())
    sslope=(socgrad*d[0,:w.n].double()).sum().item()
    print('base',q.item(),lq.item(),(c1+c2).item(),'slopes',slope,sslope)
    def score(log_scale):
        change=math.exp(log_scale)
        load(before['state'])
        original(d*change)
        load(after)
        op.x.add_(d[0],alpha=change-1.)
        op.apply(op.g,op.eq_seed,3)
        return op.metric.double().sum().item()
    base=score(0.)
    print('recovered',base)
    assert abs(base-(c1+c2).item())<2e-3
    data=[]
    for eps in [.01,.003,.001,.0003,.0001]:
        hi,lo=score(eps),score(-eps)
        derivative=(hi-lo)/(2*eps)
        data.append([eps,derivative,(derivative-sslope)/sslope])
        print(data[-1])
    (here/'freeze_scale.json').write_text(json.dumps(dict(slope_q=slope,slope_soc=sslope,fd_soc=data),indent=2))
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run()
