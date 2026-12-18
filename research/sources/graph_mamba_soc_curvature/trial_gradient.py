"""Counterfactual single-update tests on the validator. Never write live weights."""
import os,sys,gc,json
from pathlib import Path
import fb,arena
from fb import torch, gpu
from graph_policy import GraphPolicy
from fixed_sampler import advance_recorded_frame
from training.clothtransformer_online import SampleExhausted

def snapshot(w,area,requested):
    o=w.owners[0]; op=w.local.contacts[o]; h=w.history
    chunks=[(arena.chunks[0].address,(16<<30)-area.left)]+[(v.address,requested[v.address]) for v in arena.scratch.values() if v.address in requested]
    assert sum(n for _,n in chunks)<(5<<30)
    buffers=[torch.empty(n,dtype=torch.uint8,device='cuda') for _,n in chunks]
    fields=[h.r,h.dx,*h.memory,op.g,op.rhs,op.B,op.old,op.keys,op.pb,op.po,op.live,op.metric,op.eq_seed,op.free.r,w.backend.outputs[o],*w.backend.enabled,w.predictors[o].previous]
    stash=[a.clone() for a in fields]
    def transfer(restore=True):
        for (addr,size),tmp in zip(chunks,buffers):
            dst,src=(addr,tmp.data_ptr()) if restore else (tmp.data_ptr(),addr)
            gpu._cuda(arena.c.cudaMemcpyAsync,dst,src,size,arena.c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
        if restore:
            for a,b in zip(fields,stash):
                if a.numel():a.copy_(b)
    transfer(False)
    return transfer

def step(w):
    w.step(False)
    q,g,d,a,b,r=w.local.score(w,w.force())
    return dict(q=q.item(),soc=(a+b).item(),force=r.square().sum(-1).mean().sqrt().item(),ok=bool(w.result[0].item())),g

def probe(w,s,f,area,req,out):
    w.prepare([0],[0]);net=w.net
    for _ in range(15):
        if not step(w)[0]['ok']:return
    if not w.commit([0])[0]:return
    s.can_continue=True
    advance_recorded_frame(s,s.check['frame']+1)
    assert s.recorded_upload.status.item()==0
    w.prepare([0],[])
    stash=[]
    def save_args(m,args):stash.append(args)
    for j in range(1,16):
        if j not in (2,5,8,10,12,14):
            if not step(w)[0]['ok']:return
            continue
        restore=snapshot(w,area,req)
        handle=net.register_forward_pre_hook(save_args)
        ref,g=step(w)
        handle.remove()
        if not ref['ok']:return
        args=stash.pop()
        with torch.enable_grad():
            dx,_=net(*args)
            assert torch.equal(dx,w.history.dx)
            grads=torch.autograd.grad(dx,w.params,g)
        init=[p.clone() for p in w.params]
        norm=torch.stack([p.norm() for p in grads]).norm().item()
        if norm==0:restore();step(w);continue
        def setstep(x):
            for p,p0,grad in zip(w.params,init,grads):
                p.copy_(p0)
                if x:p.add_(grad,alpha=-x/norm)
        setstep(.0001)
        ratio=((net(*args)[0]-dx).norm()/dx.norm()).item()
        scale=min(.01,.0001*.01/max(ratio,1.e-12))
        rows={}
        for coeff in (0.,1.,-1.,2.,-2.,0.):
            restore()
            assert torch.equal(args[0],w.force())
            setstep(coeff*scale)
            row,_=step(w)
            row['relative_change']=((w.history.dx-dx).norm()/dx.norm()).item()
            setstep(0)
            seq=[row]
            for _ in range(j,15):
                if not seq[-1]['ok']:break
                seq.append(step(w)[0])
            rows[str(coeff) if str(coeff) not in rows else 'repeat']=seq
        record=dict(family=f,frame=s.check['frame'],outer=j,grad_norm=norm,ref=ref,rows=rows)
        print(json.dumps(record),file=out,flush=True)
        print(f,j,'start',ref['force'],'end',[(k,round(v[0]['q'],9),round(v[-1]['force'],6)) for k,v in rows.items()],flush=True)
        restore();del restore
        if not step(w)[0]['ok']:return

@torch.no_grad()
def run(t, families=('layered3','moving_support_4_layers','layered4','moving_support_3_layers'), experiment=probe, prefix='trial_gradient', weights_dir=Path('run')):
    dataset=Path(os.environ['NEDO_DATASET'])
    roots=[dataset/s for s in (dataset/'recorded_roots.txt').read_text().splitlines()]
    saved=torch.load(weights_dir/('weights_%06d.pt'%t),map_location='cpu',weights_only=True)
    net=GraphPolicy(saved['graph_model']).cuda().eval()
    net.load_state_dict(saved['network'])
    sampler=fb.RecordedRolloutSampler(roots,split='val',seed=317,online_physics=True,quadratic=True)
    remaining=set(families)
    with open(f'{prefix}_{t}.jsonl','w') as out:
        for f in sorted(sampler.catalog):
            req={}
            def record(frame,event,value):
                if event=='return' and frame.f_code.co_name=='__init__' and frame.f_code.co_filename==arena.__file__:
                    obj=frame.f_locals.get('self')
                    if hasattr(obj,'address'):req[obj.address]=max(req.get(obj.address,0),obj.nbytes)
            area=sampler.area=fb.Area()
            use=f in remaining
            if use:sys.setprofile(record)
            try:
                with area:
                    s=sampler.sample_batch(f,batch_size=1,max_attempts=32)[0]
                    if use:w=fb.WorldBatch([s],net,1)
            except SampleExhausted:continue
            finally:sys.setprofile(None)
            if use:
                print(f,s.check['frame'],flush=True)
                experiment(w,s,f,area,req,out)
                remaining.remove(f)
                del w
            torch.cuda.synchronize();del s;gc.collect()
            if not remaining:break
    assert not remaining,remaining
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        run(int(sys.argv[1]))
