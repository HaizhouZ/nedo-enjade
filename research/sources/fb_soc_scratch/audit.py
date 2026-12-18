from fb import *
from dataclasses import asdict
def check(src):
    cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
    d=next(Path('../..').glob('publish.*/dataset')).resolve()
    roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
    sampler=RecordedRolloutSampler(roots,split='train',seed=317,online_physics=True,quadratic=False)
    sampler.area=Area()
    with sampler.area:
        samples=sampler.sample_batch(src,batch_size=2,max_attempts=32)
        w=WorldBatch(samples,runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train(),2)
    w.prepare([0,1],[0,1])
    for j in range(3):
        snaps=[]
        for o,op in w.local.contacts.items():
            assert not o.contact_recovery.calls
            status,rows,state,data,c,pkt=op.inputs
            ix=rows[0,:status[0,1].item()].long();ix=ix[ix>=0]
            active=op.plane[1].squeeze(-1).bool()
            snaps.append((ix,active,state[0,ix,:3].clone(),op.plane[2][:,:,:3,0][active].clone()))
            state[0,ix,:3]=torch.randn_like(state[0,ix,:3])*100
            pkt[0,ix,17:20]=torch.randn_like(pkt[0,ix,17:20])*100
            op.plane[2][:,:,:3,0][active]=13.
            op.plane[4][:,:,:3,0][active]=27.
        before=w.force().clone()
        for o in w.owners:w.backend.evaluate_native(o,first=0,refresh=False)
        w.local.refresh(w.owners)
        after=w.force()
        err=(after-before).norm()/before.norm().clamp_min(1.e-12)
        print(src,j,'rhs rel L2',err.item(),'rows',[(len(s[0]),len(s[3])) for s in snaps],flush=True)
        assert err<1.e-5
        for op,(ix,active,force,plane) in zip(w.local.contacts.values(),snaps):
            torch.testing.assert_close(op.inputs[2][0,ix,:3],force,rtol=2.e-5,atol=1.e-5)
            torch.testing.assert_close(op.inputs[-1][0,ix,17:20],force,rtol=2.e-5,atol=1.e-5)
            torch.testing.assert_close(op.plane[2][:,:,:3,0][active],plane,rtol=2.e-5,atol=1.e-5)
        w.step(True)
        assert w.result[:3].bool().all(),w.result
        print('update',w.diagnostics.tolist(),w.grad_stats.tolist(),flush=True)
torch.manual_seed(317)
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    for src in ['moving_support_2_layers','human_layered']:check(src)
