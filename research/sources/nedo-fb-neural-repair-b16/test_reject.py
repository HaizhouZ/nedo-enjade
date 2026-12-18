"""Exercise actual production VJP with permutations and forced all-reject batches."""
import os, torch
from training.nedo_fb import fb, optim
from training.nedo_fb.protocol import CONFIG as cfg
from training.nedo_fb.model import build_model
from training.nedo_fb.gain import local_unit
from training.nedo_fb.policy import local_units
from training.enjade_matrix import apply_cloth_matrix_views
def test():
    torch.manual_seed(317)
    net=build_model("cuda").train()
    saved=torch.load('../nedo-fb-neural-b16/generic/run/weights_400000.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(saved['network'])
    pool=fb.Pool(cfg,net,'cuda',torch.Generator().manual_seed(317))
    w=pool.world
    ids=list(range(16))
    frames=[s.check['frame'] for s in w.samples]
    b=fb.Batch(pool)
    def rewind():
        for s,fr in zip(w.samples,frames):s.probe.prepare(fr)
        w.prepare(ids,ids)
    orig=w.max_move_sq.clone()
    for j in range(5):
        rewind()
        perm=torch.randperm(16).tolist()
        w.max_move_sq.copy_(orig)
        w.max_move_sq[:(16 if j==4 else 8)]=0
        before=torch.stack([x[:w.n] for x in w.backend.trials]).clone()
        pre=torch.stack(w.rhs)[:,:w.n].clone()
        h=w.hist.clone()
        if j==4:
            d,params=net(gradient=-pre,history=h,q=None,pinned=w.mask,graph=w.graph,trace=True)
            with torch.no_grad():
                full=torch.nn.functional.pad(d,(0,0,0,w.backend.trials[0].size(0)-w.n))
                assert w.local.training_quadratic(w,full).all()
                linear=torch.stack([w.local.frozen[o][1] for o in w.owners])
                rad=(d*linear).sum((1,2))
                assert (rad.abs()>0).all()
                def quadratic(t):
                    out=[]
                    for lane,owner in enumerate(w.owners):
                        ad=apply_cloth_matrix_views(w.local.views[owner],t*full[lane],w.local.frozen[owner][2])[:w.n]
                        out.append((t*d[lane]*(.5*ad-pre[lane])).sum())
                    return torch.stack(out)
                fd=(quadratic(1.01)-quadratic(.99))/.02
                rel=(fd-rad).norm()/rad.norm()
                print("fd vs rad",fd.cpu().tolist(),rad.cpu().tolist())
                assert rel<.003, rel
            independent=torch.autograd.grad(d,params,linear)
            raw=torch.cat([v.flatten(1) for v in independent],1)
            exp=(local_unit(raw) if cfg.backward=='unit' else raw).sum(0)
            rewind()
        done,_,finite=b.iterate_and_backward(w.samples,perm)
        accepted=set(i for i,_ in done)
        rejected=set(ids)-accepted
        assert finite and w.contributed==16
        if j<4:assert not accepted.intersection(range(8)) and len(accepted)>0
        else:assert not done and w.capture is not None
        assert all(torch.equal(w.hist[k],h[k]) for k in rejected)
        assert all(torch.equal(w.backend.trials[k][:w.n],before[k]) for k in rejected)
        m=b.metrics()
        print(cfg.backward,j,len(done),m['reject_q_samples'],m['reject_grad_nonzero'],m['grad_norm'],flush=True)
        assert m['reject_grad_nonzero']==m['reject_q_samples']==len(rejected)
        assert m['skipped_updates']==0
    got=torch.cat([p.grad.reshape(-1) for p in net.parameters()])
    err=(got-exp).norm()/exp.norm()
    print('all rejected, graph active, radial fd relative error',float(rel),'VJP relative error',float(err))
    assert err<.01
    assert m['accepted_fraction']==0 and m['backprop_fraction']==1
    assert m['force_rms_N_median'] is None
    print('PASS',cfg.backward,flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):test()
