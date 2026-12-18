"""Branch on identical warm starts or a single identical pre-trial in the 50k validation."""
import trial_gradient as t, json
from fb import gpu, torch

def crisis(w,s,f,area,req,out):
    assert f=='layered4'
    w.prepare([0],[0])
    for _ in range(15):assert t.step(w)[0]['ok']
    assert w.commit([0])[0]
    s.can_continue=True
    t.advance_recorded_frame(s,s.check['frame']+1)
    assert s.recorded_upload.status.item()==0
    w.prepare([0],[])
    net=w.net
    params={i:torch.load(f'run/weights_{i:06d}.pt',map_location='cuda',weights_only=True)['network'] for i in (20000,30000,40000,50000)}
    result={}
    def emit(tag,seq):
        result[tag]=seq
        print(tag,'first',seq[0],'last',seq[-1],flush=True)
    for start in (1,5):
        restore=t.snapshot(w,area,req)
        initial=w.force().clone()
        for which in (50000,40000,30000,20000,'clear_memory','repeat'):
            restore()
            assert torch.equal(initial,w.force())
            net.load_state_dict(params[which if isinstance(which,int) else 50000])
            seq=[]
            for j in range(start,16):
                if which=='clear_memory':
                    for tensor in w.history.memory:tensor.zero_()
                row,g=t.step(w)
                seq.append(row)
                if start==5:net.load_state_dict(params[50000])
                if not row['ok']:break
            emit(f'{start}_{which}',seq)
        restore();net.load_state_dict(params[50000])
        if start==1:
            for _ in range(4): assert t.step(w)[0]['ok']
            del restore
    stash=[]
    h=net.register_forward_pre_hook(lambda m,args:stash.append(args))
    row,g=t.step(w);h.remove()
    args=stash.pop()
    original_mem=[a.clone() for a in w.history.memory]
    dx=w.history.dx.clone()
    with torch.enable_grad():
        pred,_=net(*args)
        grads=torch.autograd.grad(pred,w.params,g)
    norm=torch.stack([p.norm() for p in grads]).norm()
    def perturb(a):
        net.load_state_dict(params[50000])
        for p,grad in zip(w.params,grads):p.add_(grad,alpha=-a/norm.item())
    perturb(.0001)
    scale=.0001*.01/(((net(*args)[0]-dx).norm()/dx.norm()).item())
    for coeff in (0,.01,-.01,.1,-.1,1,-1):
        restore()
        perturb(coeff*scale)
        item,_=t.step(w)
        item['relative_change']=((w.history.dx-dx).norm()/dx.norm()).item()
        # Leave only the actual displacement and physics changed.
        for a,m in zip(w.history.memory,original_mem):a.copy_(m)
        net.load_state_dict(params[50000])
        seq=[item]
        for _ in range(10):
            item,_=t.step(w);seq.append(item)
            if not item['ok']:break
        emit('dx_only_'+str(coeff),seq)
    print(json.dumps(result),file=out)

if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        t.run(50000, ('layered4',), crisis, 'crisis')
