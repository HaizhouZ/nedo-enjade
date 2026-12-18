"""Find a finite descent correction using the trial's own recovered SOC force law."""
import json
import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu
from pd_load_probe import out, view, pause_if_requested


def support(op,shell):
    n=op.n
    es=shell.elements[:,:4].cpu().numpy().astype('int64')
    es[:shell.membranes,3]=-1
    live=op.inputs[1][0,:int(op.inputs[0][0,1])].long()
    live=live[live>=0]
    live=live[(op.inputs[2][0,:,live]==op.keys[0,:,live]).all(0)]
    def free_ids(p):
        ids=p[:,:4].contiguous().view(torch.int32).clone()
        ids[p[:,4:8]==0]=-1
        return ids.cpu().numpy()
    new=free_ids(op.inputs[-1][0,live])
    old=free_ids(op.old[live])
    a,b=np.vstack([es,new]),np.vstack([es,old])
    rows=np.broadcast_to(a[:,:,None],(len(a),4,4)).ravel()
    cols=np.broadcast_to(b[:,None,:],(len(a),4,4)).ravel()
    valid=(rows>=0)&(rows<n)&(cols>=0)&(cols<n)
    rows=np.r_[np.arange(n),rows[valid]]
    cols=np.r_[np.arange(n),cols[valid]]
    return sparse.csr_matrix((np.ones(len(rows),dtype=bool),(rows,cols)),shape=(n,n))


def jacobian(state,op,o):
    n=op.n
    score=lambda:state.local.score(state,state.force())[1][0]
    original=op.rhs[:n].clone()
    try:
        op.rhs[:n].zero_()
        extra=score().clone()
        pattern=support(op,state.local.shell[o])
        conflict=(pattern@pattern.T).tocsr()
        colors=np.full(n,-1,dtype=int)
        for i in np.argsort(-np.diff(conflict.indptr)):
            used=set(colors[conflict.indices[conflict.indptr[i]:conflict.indptr[i+1]]])
            c=0
            while c in used:c+=1
            colors[i]=c
        row,col=pattern.nonzero()
        blocks=np.empty((len(row),3,3))
        for c in range(colors.max()+1):
            pause_if_requested(torch.cuda.synchronize)
            idx=torch.as_tensor(np.flatnonzero(colors==c),device=original.device)
            mask=colors[row]==c
            for j in range(3):
                op.rhs[:n].zero_()
                op.rhs[idx,j]=-1
                jt=(score()-extra).cpu().double().numpy()
                blocks[mask,j]=jt[col[mask]]
        J=sparse.bsr_matrix((blocks,col,pattern.indptr),shape=(3*n,3*n)).tocsc()
        test=np.random.default_rng(317).normal(size=(n,3))
        op.rhs[:n].copy_(-torch.as_tensor(test,device=original.device))
        truth=(score()-extra).cpu().double().numpy().ravel()
        err=np.linalg.norm(J.T@test.ravel()-truth)/np.linalg.norm(truth)
        assert err<2e-4,err
        return J,err
    finally:
        op.rhs[:n].copy_(original)


def check(k,state,o,op,restore):
    n=state.n
    def replay(d=None):
        pause_if_requested(torch.cuda.synchronize)
        restore()
        if d is not None:
            def proposal(full):
                step=torch.zeros_like(full)
                step[0,:n]=d
                return step
            state.search=proposal
        state.step(False)
        if not bool(state.result[0]) or bool(view(o.integration.status)[0,2]):return None
        q,_,dyn,normal,tangent,r=state.local.score(state,state.force())
        r=r[0].double()
        return dict(loss=float(q),dyn=float(dyn),soc=float(normal+tangent),
                    force_rms_N=float(r.norm()/n**.5),net_force_N=float(r.sum(0).norm()),
                    rms_step_mm=float(op.z[:n].double().norm()/n**.5)*1000)
    base=replay()
    current=op.z[:n].clone()
    start=current.clone()
    record=dict(frame=k,outer=15,baseline=base,steps=[])
    for iteration in range(6):
        baseline=replay(current)
        r=-op.rhs[:n].cpu().double().numpy().ravel()
        J,error=jacobian(state,op,o)
        delta=splu(J).solve(-r)
        linear_error=np.linalg.norm(J@delta+r)/np.linalg.norm(r)
        direction=torch.as_tensor(delta.reshape(n,3),device=current.device).float()
        alternatives=[]
        accepted=None
        for power in range(12):
            scale=.5**power
            candidate=current+scale*direction
            result=replay(candidate)
            alternatives.append(dict(scale=scale,result=result))
            if result is not None and result['dyn']<baseline['dyn'] and result['loss']<baseline['loss']:
                accepted=candidate
                break
        record['steps'].append(dict(vjp_relative_error=error,linear_solve_error=linear_error,alternatives=alternatives))
        print(iteration,'proposed mm',np.linalg.norm(delta)*1000/n**.5,'last',alternatives[-1],flush=True)
        if accepted is None:break
        current=accepted
    record['final']=replay(current)
    record['change_mm']=float((current-start).double().norm()/n**.5)*1000
    np.savez_compressed(out/f'soc_descent_{k}.npz',initial=start.cpu().numpy(),accepted=current.cpu().numpy())
    (out/f'soc_descent_{k}.json').write_text(json.dumps(record,indent=2,allow_nan=False))
