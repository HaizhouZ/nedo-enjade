"""Exercise compiled steps and two cached frame transitions per world without updating any weights."""
from dataclasses import asdict,replace
import fb, os, torch, math
from pathlib import Path

def forces(op):
    slots=op.inputs[1][0,:int(op.inputs[0][0,1])].long()
    ii=slots[(slots>=0)&(slots<op.cap)]
    m=op.inputs[3].reshape(-1,8)[ii,:3].clone()
    pt=op.plane
    p=(pt[2].reshape(-1,pt[2].shape[2])[:,:3][pt[1].reshape(-1)!=0].clone()
       if op.p else m[:0])
    return m,p

def check():
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    cfg=replace(cfg,train=replace(cfg.train,pool_size=8,batch_size=8))
    torch.manual_seed(cfg.seed)
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train()
    pool=fb.Pool(cfg,net,torch.device('cuda'),torch.Generator().manual_seed(cfg.seed))
    w=pool.world
    totals=[0,0];saw_warm=0;saw_cold=0
    for cycle in range(4):
        for it in range(4):
            ok,finite,_,_=w.run(list(range(8)))
            assert finite and all(ok),(cycle,it,ok,finite)
        assert w.capture is not None
        prevs=[w.predictors[o].velocity.clone() for o in w.owners]
        assert all(w.commit(list(range(8))))
        for j,s in enumerate(pool.episodes):
            s.can_continue=(cycle+j)%2==0
            s.horizon=128
        pool.sampler.reseed(pool.episodes,w.stage,window=128,continuous=True)
        cold=[i for i,s in enumerate(pool.episodes) if not s.check['continued']]
        init=[(op.free.target.clone(),op.x.clone(),forces(op)) for op in w.local.contacts.values()]
        w.prepare(list(range(8)),cold)
        for j,o in enumerate(w.owners):
            pr=w.predictors[o]; op=w.local.contacts[o]
            target,x,ff=init[j]
            assert torch.equal(target,op.free.target) and torch.equal(x[op.n:],op.x[op.n:])
            previous=pr.velocity if j in cold else prevs[j]
            assert torch.equal(previous,pr.previous)
            dy=((previous.double()-pr.velocity.double())/300.).clamp(0.,9.81/300**2)
            err=(op.x[:op.n,2].double()-(pr.old[:,2].double()+pr.velocity.double()/300.-dy)).abs().max().item()
            assert err<2.e-7,err
            if j in cold:
                saw_cold+=1
                assert torch.count_nonzero(w.hist.last_update[j])==torch.count_nonzero(w.hist.last_gradient[j])==0
                assert not any(t.count_nonzero().item() for t in ff), (j,'stale forces on new sample')
                assert not pr.drop.count_nonzero().item()
            else:
                saw_warm+=1
                for b,f in enumerate(ff):totals[b]+=int((f.norm(dim=-1)>1.e-8).sum())
            for a,b in zip(ff,forces(op)):assert torch.equal(a,b)
        print('cycle',cycle,'cold',cold,'warm forces mesh,plane',totals,flush=True)
    assert saw_warm>=4 and saw_cold>=4 and totals[0]>0
    print('PASS warm',saw_warm,'cold',saw_cold,'graph',w.capture is not None,flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):check()
