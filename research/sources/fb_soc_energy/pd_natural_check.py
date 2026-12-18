"""Direct-solve reference on the frozen free/free matrix for a single common trial."""
import json
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu
from pd_load_probe import out, view, pause_if_requested
from training.enjade_matrix import apply_cloth_matrix_views


def extract(views,n):
    rows,meta,coeff,diagonal=views
    intervals=rows.flatten()[:4*n].reshape(n,4).cpu().numpy()
    lengths=intervals[:,1]-intervals[:,0]
    row=np.repeat(np.arange(n),lengths)
    slot=np.arange(len(row))+np.repeat(intervals[:,0]-np.r_[0,lengths.cumsum()[:-1]],lengths)
    ids,refs=meta[torch.as_tensor(slot,device=meta.device),:2].cpu().numpy().T
    keep=ids<n
    ids,refs,row=ids[keep],refs[keep],row[keep]
    a,b=np.indices((3,3))
    low,high=np.minimum(a,b),np.maximum(a,b)
    index=np.where(refs[:,None,None]&2,low*3-low*(low+1)//2+high,
                   np.where(refs[:,None,None]&1,3*b+a,3*a+b))+(refs[:,None,None]>>2)
    vals=coeff.flatten()[torch.as_tensor(index,device=coeff.device)].cpu().double().numpy()
    def bsr(values,cols,counts):
        return sparse.bsr_matrix((values,cols,np.r_[0,counts.cumsum()]),shape=(3*n,3*n)).tocsc()
    return bsr(vals,ids,np.bincount(row,minlength=n))+bsr(diagonal[:3*n,3:6].cpu().double().numpy().reshape(n,3,3),np.arange(n),np.ones(n,dtype=int))


def check(k,state,o,op,line,restore):
    n=state.n
    restore()
    o.pcg.initialize()
    o.assembly()
    assert not line.diag.any()
    b_pre=line.rhs[:n].detach().cpu().double().numpy().copy().ravel()
    A=extract(line.views,n)
    rng=np.random.default_rng(317)
    probe=line.direction.new_zeros(line.direction.shape)
    probe[:n]=torch.as_tensor(rng.normal(size=(n,3)),device=probe.device)
    native=apply_cloth_matrix_views(line.views,probe)[:n].cpu().double().numpy().ravel()
    action=A@probe[:n].cpu().numpy().ravel()
    matrix_error=np.linalg.norm(action-native)/np.linalg.norm(native)
    sym=sparse.linalg.norm(A-A.T)/sparse.linalg.norm(A)
    assert matrix_error<2e-5 and sym<1e-5,(matrix_error,sym)
    A=((A+A.T)*.5).tocsc()
    solve=splu(A).solve
    def replay(d=None):
        pause_if_requested(torch.cuda.synchronize)
        restore()
        if d is not None:
            def propose(full):
                step=torch.zeros_like(full);step[0,:n]=d
                return step
            state.search=propose
        state.step(False)
        assert state.result[0] and not view(o.integration.status)[0,2]
        q,g,dyn,a,b,r=state.local.score(state,state.force())
        rr=r[0].cpu().double().numpy().flatten()
        y=solve(rr)
        err=np.linalg.norm(A@y-rr)/np.linalg.norm(rr)
        return .5*float(y@rr),float(a+b),y,err
    from natural_metric import FrozenMetric
    restore()
    natural=FrozenMetric(o,n)
    natural.freeze()
    E,phi,y,err=replay()
    r_live=-op.rhs[:n].clone()
    gpu_y=natural.solve(r_live).double().cpu().numpy().ravel()
    print('GPU residual and solution error',float(natural.relative_error),np.linalg.norm(gpu_y-y)/np.linalg.norm(y),flush=True)
    d=op.z[:n].clone()
    saved=op.rhs[:n].clone()
    op.rhs[:n].copy_(-torch.as_tensor(y.reshape(n,3),device=d.device))
    g=state.local.score(state,state.force())[1][0].clone()
    op.rhs[:n].copy_(saved)
    op.rhs[:n].zero_()
    g_contact=state.local.score(state,state.force())[1][0].clone()
    op.rhs[:n].copy_(saved)
    g_reference=g-g_contact
    linear_r=A@d.detach().cpu().double().numpy().ravel()-b_pre
    linear_y=solve(linear_r)
    linear_identity_error=np.linalg.norm(A.T@linear_y-linear_r)/np.linalg.norm(linear_r)
    restore()
    from pd_load_probe import fb
    with torch.enable_grad():
        prediction,_,leaves=fb.sample_step(state.net,-state.force(),state.hist,state.mask,state.graph)
    torch.testing.assert_close(prediction[0],d,rtol=1e-3,atol=2e-9)
    def pullback(seed):
        grads=torch.autograd.grad(prediction,leaves,seed[None].float(),retain_graph=True)
        return torch.cat([grad.reshape(-1) for grad in grads]).double()
    def alignment(ref,candidate):
        ref=ref.reshape(-1).double()
        candidate=candidate.reshape(-1).double()
        return dict(cosine=float(ref@candidate/(ref.norm()*candidate.norm())),
                    relative_error=float((ref-candidate).norm()/ref.norm()),
                    norm_ratio=float(candidate.norm()/ref.norm()))
    grad_compare=dict(output=alignment(g_reference,r_live),
                      parameters=alignment(pullback(g_reference),pullback(r_live)),
                      linear_identity_error=float(linear_identity_error))
    def dot(a,b):return float((a.double()*b.double()).sum())
    checks={}
    for label,move in [('learned',d),('vertical',torch.zeros_like(d))]:
        if label=='vertical':move[:,2]=1e-6
        h=.05 if label=='learned' else .5
        ep,pp,*_=replay(d+h*move)
        em,pm,*_=replay(d-h*move)
        checks[label]=dict(analytic=dot(g,move),finite_diff=(ep+pp-em-pm)/(2*h))
    (out/f'natural_vjp_{k}.json').write_text(json.dumps(grad_compare,indent=2,allow_nan=False))
    archive=np.load(out/f'matched_{k}_vectors.npz')
    rows={}
    for label in ['initial','nedo','native_pcg','pcg_soc','nedo_native']:
        r=archive[label+'_R'].ravel()
        equivalent=solve(r)
        rows[label]=dict(natural_J=.5*float(r@equivalent),euclidean_N2=.5*float(r@r),
                         equivalent_rms_mm=float(np.linalg.norm(equivalent)*1000/np.sqrt(n)),
                         net_force_N=np.linalg.norm(r.reshape(n,3).sum(axis=0)),free_rms_N=np.linalg.norm(r)/np.sqrt(n))
    result=dict(frame=k,outer=15,matvec_error=matrix_error,symmetry_error=sym,
                relative_solve_residual=err,gpu_relative_residual=float(natural.relative_error),gpu_solution_error=float(np.linalg.norm(gpu_y-y)/np.linalg.norm(y)),post_natural_J=E,post_soc_J=phi,checks=checks,common_metric=rows)
    (out/f'natural_{k}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)
