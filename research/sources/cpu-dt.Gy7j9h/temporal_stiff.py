from temporal_cpu import *
actor.load_state_dict(torch.load(folder/(tag+'.pt'),weights_only=True,map_location='cpu'))
@torch.no_grad()
def path(i,hz,factor,clear):
    mesh=copy.copy(obj(i));mesh.K=mesh.K*factor
    q=Problem(mesh,hz)
    # Same initial position and force for both stiffnesses. Smooth, zero net load.
    r=mesh.target; xy=(r-r.min(0))/np.maximum(np.ptp(r,axis=0),1e-6)
    a,b=xy[:,0],xy[:,1]
    acc=np.stack([np.cos(np.pi*a),np.cos(np.pi*b),np.sin(np.pi*a)*np.sin(np.pi*b)],axis=1)
    acc-=np.average(acc,axis=0,weights=mesh.mass[::3])
    rhs=mesh.mass*acc.ravel()*2.
    target=q.solve(rhs) if hasattr(q,'solve') else factorized(q.H.tocsc())(rhs)
    assert np.linalg.norm(q.H@target-rhs)<1.e-8*np.linalg.norm(rhs)
    st=(-torch.from_numpy(target).view(1,-1,3),*q.start()[1:])
    assert np.allclose(q.grad(st[0]).numpy().ravel(),-rhs,rtol=1e-5,atol=1e-10)
    hist={}
    for k in range(1,51):
        if clear:block.h=()
        st=resetstep(q,st,k-1)
        if k in (1,3,5,10,12,20,30,50):
            hist[k]=st[0].numpy().ravel()+target
    return target,hist,acc.ravel()
with open(folder/(tag+'.stiff'),'w') as f:
    w=csv.writer(f);w.writerow('i hz clear k err_mm resp_err_mm ref_mm projected_gain cos drive_gain'.split())
    for i in test_ids:
        for hz in (30,60):
            for clear in ([0] if mode=='mlp' else [0,1]):
                a,A,drive=path(i,hz,.5,clear);b,B,_=path(i,hz,2,clear)
                diff=a-b
                for k in A:
                    d=A[k]-B[k]
                    w.writerow([i,hz,clear,k,(mm(A[k]-a)+mm(B[k]-b))/2,mm(d-diff),mm(diff),d@diff/(diff@diff),d@diff/(np.linalg.norm(d)*np.linalg.norm(diff)+1.e-40),d@drive/(diff@drive)])
                f.flush()
print('done')
