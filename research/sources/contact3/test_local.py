import os
os.environ["SCHUR_LOCAL"]="0"
from fb import *
from local_action import LocalAction
from dataclasses import asdict
def check(source):
    cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
    d=next(Path('../..').glob('publish.*/dataset')).resolve()
    roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
    sampler=RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True,quadratic=True)
    sampler.area=Area()
    with sampler.area:samples=sampler.sample_batch(source,batch_size=2,max_attempts=32)
    w=WorldBatch(samples,runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train(),2)
    w.prepare([0,1],[])
    be=w.backend
    local=LocalAction(be,w.owners)
    for k in range(4):
        full=torch.zeros_like(torch.stack(be.trials))
        full[:,w.idx]=torch.randn_like(full[:,w.idx])*1e-6
        enabled=w.valid(w.force())
        be.load_proposal(full,enabled)
        hd=action(w.views,full,enabled,w.sel,w.idx)
        w.stage(local)
        act=torch.stack(local.y)[:,w.idx]
        w.stage(lambda o:be.force[o]())
        rhs=torch.stack(list(be.outputs.values()))[:,w.idx]
        packed=torch.stack(be.energy_diagonals)[:,w.idx].contiguous()
        mat=packed.double()[...,[0,1,2,1,3,4,2,4,5]].reshape(2,-1,3,3)
        g=rhs.contiguous();h=torch.randn_like(g)
        x,y=solve_pair(packed,g,h)
        ref=torch.linalg.solve(mat,torch.stack([g,h],-1).double())
        delta=(torch.stack([x,y],-1)-ref).norm()/ref.norm()
        assert delta<2e-6,delta
        print("LDL",delta.item(),mat.diagonal(dim1=-2,dim2=-1).min().item())
        rel=lambda x,y:((x-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-20)).tolist()
        print(source,k,enabled.tolist(),rel(act,hd),rel(rhs,w.force()),[o.integration.status[0,1].item() for o in w.owners],flush=True)
        assert enabled.all() and max(rel(act,hd))<2e-5 and max(rel(rhs,w.force()))<2e-5
        be.advance(w.stage)
    torch.cuda.synchronize()
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    for source in sys.argv[1:]:check(source)
