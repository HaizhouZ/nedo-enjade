from fb import *
from dataclasses import asdict
from bipot import Operator
def check(source):
    cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
    d=next(Path('../..').glob('publish.*/dataset')).resolve()
    roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
    sampler=RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True)
    sampler.area=Area()
    with sampler.area:samples=sampler.sample_batch(source,batch_size=2,max_attempts=32)
    w=WorldBatch(samples,runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train(),2)
    w.prepare([0,1],[])
    be=w.backend
    op=w.local
    for k in range(3):
        full=torch.zeros_like(torch.stack(be.trials))
        full[:,w.idx]=torch.randn_like(full[:,w.idx])*1e-6
        enabled=w.valid(w.force())
        def score(d):
            be.load_proposal(d,enabled)
            return op.score(w,w.force())
        val,g,b,n,t,r=score(full)
        v=torch.zeros_like(full)
        v[:,w.idx]=g/g.flatten(1).norm(dim=1)[:,None,None].clamp_min(1.e-20)
        h=2.e-7
        fd=(score(full+h*v)[0]-score(full-h*v)[0])/(2*h)
        pred=(g*v[:,w.idx]).sum((1,2))
        print(source,k,torch.stack([val,b,n,t,fd,pred],1).tolist(),flush=True)
        assert enabled.all() and torch.isfinite(val).all()
        assert torch.allclose(fd,pred,rtol=.035,atol=.001)
        be.load_proposal(full,enabled)
        be.advance(w.stage)
torch.manual_seed(317)
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    for source in sys.argv[1:]:check(source)
