from fb import *
from check_mixed import verify_mesh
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
        d=torch.randn_like(torch.stack(w.backend.trials))*2e-5
        d[:,w.n:]=0
        def inspect(op):
            status,rows,keys,state,data,c,P=op.inputs
            ix=rows[0,:status[0,1].item()].long();ix=ix[ix>=0];ix=ix[c[0,ix]>0]
            pkt=P[0,ix]
            ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
            return ix,ids,wt
        for o,op in w.local.contacts.items():
            assert not o.contact_recovery.calls
            ix,ids,wt=inspect(op)
            scatter=torch.zeros_like(op.x)
            scatter.index_add_(0,ids.clamp_min(0).flatten(),(op.B[ix,None,:3]*wt[:,:,None]).flatten(0,1))
            actual=w.backend.outputs[o]+op.free.r
            torch.testing.assert_close(scatter,actual,atol=.001,rtol=1e-4)
        w.local.recover(d)
        for i,op in enumerate(w.local.contacts.values()):
            ix,ids,wt=inspect(op)
            status,rows,keys,state,data,c,P=op.inputs
            if len(ix)==0:continue
            X=op.x.double();delta=d[i].double()
            y=((X+delta)[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
            n=state[0,ix,4:7].double()
            a=state[0,ix,:3].double()
            f=op.old[ix,17:20].double()
            torch.testing.assert_close(P[0,ix,17:20].double(),f)
            dat=data[0].T[ix].double()
            dot=lambda x,y:(x*y).sum(-1)
            L=dot(n,f);T=f-n*L[:,None]
            slip=y-dat[:,:3];slip-=n*dot(n,slip)[:,None]
            g=dot(n,y)-dat[:,15]
            q=op.i[0,Field.fb_inverse].view(torch.float32).item()
            width=op.i[0,Field.mesh_width].view(torch.float32).item()
            rho=c[0,ix].double()*q
            mu=dat[:,12]
            l0=dot(n,a);t0=a-n*l0[:,None]
            bn=g+(rho*L).clamp_max(width)+mu*slip.norm(dim=-1)+rho*(L-l0)
            bt=mu[:,None]*slip+(rho/mu.clamp_min(1e-9))[:,None]*(T-t0)
            mask=(mu>0)&(n.norm(dim=1)>.99)
            defect=(bn-bt.norm(dim=1)).clamp_max(0).abs()
            comp=(L*bn+dot(T,bt)/mu.clamp_min(1e-9)).abs()/(1+L.abs())
            err=torch.maximum(defect,comp)[mask]
            if len(err):
                print(src,j,'contacts',len(ix),'max dual feasibility / scaled orthogonality m',float(err.max()),flush=True)
                assert err.max()<2e-6
        w.backend.load_proposal(d,torch.ones(2,dtype=torch.bool,device='cuda'))
        w.backend.advance(w.stage);w.local.refresh(w.owners,2)
        for o,op in w.local.contacts.items():
            ix,ids,wt=inspect(op)
            match=(op.inputs[2][0,:,ix]==op.keys[0,:,ix]).all(0)
            expected=torch.where(match[:,None],op.old[ix,17:20],0.)
            torch.testing.assert_close(op.inputs[3][0,ix,:3],expected)
        q,grad,work,a,b,rr=w.local.score(w,w.force())
        for ii,op in enumerate(w.local.contacts.values()):
            if not op.p:verify_mesh(op,grad[ii])
            expected=-((op.rhs+op.free.r)*op.z).sum()
            print('check_work',float(work[ii]),float(expected),op.z.norm().item(),(op.rhs+op.free.r).norm().item(),flush=True)
            torch.testing.assert_close(work[ii],expected,atol=2.e-5,rtol=1.e-4)
        w.step(True)
        for op in w.local.contacts.values():
            print('net_work',op.metric.tolist(),-((op.rhs+op.free.r)*op.z).sum().item(),op.z.norm().item(),flush=True)
        assert w.result[:3].bool().all(),w.result
        print('update',w.diagnostics.tolist(),w.grad_stats.tolist(),flush=True)
from enjade.common.fields import Field
torch.manual_seed(317)
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    for src in ['moving_support_2_layers','human_layered']:check(src)
