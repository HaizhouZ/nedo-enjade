from learn_fit import *
from hyper import Inference
import os,time,traceback
ctx=mp.get_context('fork')
def work(rank,sync,buf,models):
    os.sched_setaffinity(0,{8+rank})
    try:
        for i,obj in models:
            batch=8 if i>=12 else 16
            count=batch//8
            q=Problem(obj,30)
            def inputs(st,g):
                return (g,st[1],st[2],q.context,q.diag,q.graph.neighbors,q.graph.row_ptr)
            args=inputs(q.start(),q.grad(q.e))
            if rank==0:net.load_state_dict(init)
            sync.wait()
            m=Inference().train()
            model=torch.jit.trace(m,args,check_trace=False)
            params=list(model.parameters())
            assert params[0].data_ptr()==next(net.parameters()).data_ptr()
            torch.testing.assert_close(model(*args),m(*args),rtol=1e-4,atol=1e-5)
            optim=optims(model,1e-4) if rank==0 else None
            for nonlinear in (False,True):
                sync.wait()
                if rank==0:net.load_state_dict(init);optim=optims(model,1e-4)
                sync.wait()
                def initst(j):
                    st=q.start()
                    return (st[0]*(1+.015*(2*rank+j))*(1 if j==0 else -1),*st[1:])
                def evaluate_cpu(e):
                    if nonlinear:
                        force,H=obj.assemble(e.numpy().ravel())
                        return tensor(force-obj.load+q.mass*e.numpy().ravel()),H+sp.diags(q.mass)
                    return q.grad(e),q.H
                clocks=[]
                for j in range(30):
                    if j==10:sync.wait();start=time.perf_counter()
                    if j%20==10 or j==0:
                        states=[initst(l) for l in range(count)]
                        phys=[evaluate_cpu(st[0]) for st in states]
                    buf[rank].zero_()
                    for l in range(count):
                        st=states[l];g,H=phys[l]
                        if nonlinear:q.diag=tensor(H.diagonal())
                        d=model(*inputs(st,g));u,v,sec=projected_basis(d,st[2])
                        dx=projected_step(u,v,sec,g,Action.apply(u.detach(),H),Action.apply(v.detach(),H))
                        e=st[0]+dx.detach().double()
                        phys[l]=evaluate_cpu(e);states[l]=(e,g,dx.detach())
                        dx.backward(unit(phys[l][0]))
                        grad=torch.cat([p.grad.flatten() for p in params])
                        buf[rank].add_(grad/grad.norm().clamp_min(1e-10))
                        model.zero_grad(set_to_none=True)
                    sync.wait()
                    if rank==0:
                        flat=buf.mean(0)/count
                        for p,v in zip(params,flat.split([p.numel() for p in params])):p.grad=v.view_as(p)
                        update(optim,model)
                    sync.wait()
                    if j in (19,29):
                        tm=time.perf_counter();clocks.append(tm-start);start=tm
                if rank==0:
                    print(json.dumps(dict(case=i,n=len(obj.mass)//3,batch=batch,nonlinear=nonlinear,ms=1000*sum(clocks)/20,ups=20/sum(clocks),windows=clocks)),flush=True)
            sync.wait()
        assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
    except BaseException:
        sync.abort();traceback.print_exc();raise
if __name__=='__main__':
    models=[]
    import sweep,hyper
    hyper.eigsh=lambda *args,**kwargs:[0.] # spectral diagnostic unused in timing
    paths={}
    for line in open(sweep.data/'proposals.jsonl'):
        a=json.loads(line)
        name=a['clip'].split('/')[0]
        if name in ('human_layered','human_single') and a.get('archive') and a['accepted']:paths.setdefault(name,a['archive'])
        if len(paths)==2: break
    sweep.panel.extend([{'path':paths[n]} for n in ('human_single','human_layered')])
    for i in (47,48):
        try:models.append((i,Membrane(i)))
        except Exception:traceback.print_exc()
    init=copy.deepcopy(net.state_dict())
    net.share_memory()
    buf=torch.zeros((8,sum(p.numel() for p in net.parameters()))).share_memory_()
    sync=ctx.Barrier(8,timeout=60)
    procs=[ctx.Process(target=work,args=(k,sync,buf,models)) for k in range(1,8)]
    for p in procs:p.start()
    work(0,sync,buf,models)
    for p in procs:p.join();assert p.exitcode==0
