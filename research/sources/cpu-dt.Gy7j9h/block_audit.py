"""CPU-only cross-check against independent scipy CG with identical fixed block inverses."""
from nonlinearity import Membrane, tensor, evaluate, projected_basis, projected_step, torch, np, sp, mm, CASES, HZ, root, sys, csv
from scipy.sparse.linalg import cg, LinearOperator

def run(i):
    obj=Membrane(i)
    n=len(obj.e)//3
    t=obj.t
    adj=sp.csr_matrix((np.ones(t.size),(t.ravel(),np.roll(t,1,1).ravel())),shape=(n,n))
    adj=adj.maximum(adj.T)
    components,lab=sp.csgraph.connected_components(adj,directed=False)
    degree=np.diff(adj.indptr)
    print(i,n,len(t),adj.nnz//2,np.bincount(lab),np.min(degree),np.median(degree),np.max(degree),flush=True)
    for hz in HZ:
        _,H=evaluate(obj,obj.e,0.,obj.mass*hz**2,1.)
        D=H.diagonal()
        idx=np.arange(3*n).reshape(n,3)
        blocks=np.asarray(H[idx[:,:,None].ravel().repeat(3),np.tile(idx,(1,3)).ravel()]).reshape(-1,3,3)
        np.testing.assert_allclose(blocks.diagonal(axis1=1,axis2=2).ravel(),D)
        assert np.linalg.eigvalsh(blocks).min()>0
        off=blocks.copy()
        off[:,range(3),range(3)]=0
        inv=np.linalg.inv(blocks)
        for tag,pre in [('scalar',lambda r:r/D),('block',lambda r:np.einsum('nij,nj->ni',inv,r.reshape(-1,3)).ravel())]:
            ref=[]
            _,info=cg(H,np.zeros_like(obj.e)+H@obj.e,x0=np.zeros_like(obj.e),M=LinearOperator(H.shape,matvec=pre,dtype=float),
                      rtol=0,atol=0,maxiter=50,callback=lambda x:ref.append(obj.e-x))
            assert len(ref)==50 and info==50
            exact=obj.e.copy();reg=obj.e.copy();s=None;last=torch.zeros_like(tensor(reg))
            for k in range(50):
                g=H@exact
                d=-pre(g)
                V=np.stack([d] if s is None else [d,s],axis=1)
                V/=np.linalg.norm(V,axis=0)
                s=V@np.linalg.solve(V.T@(H@V),-V.T@g)
                exact+=s
                grad=H@reg
                u,v,second=projected_basis(tensor(-pre(grad)),last)
                mul=lambda x:tensor(H@x.numpy().ravel())
                last=projected_step(u,v,second,tensor(grad),mul(u),mul(v))
                reg+=last.numpy().ravel()
                yield dict(case=i,vertices=n,triangles=len(t),edges=adj.nnz//2,components=components,degree_median=np.median(degree),
                           offdiag_fraction=np.linalg.norm(off)/np.linalg.norm(blocks),hz=hz,pre=tag,k=k+1,
                           pcg=mm(ref[k]),smcg=mm(reg),exact=mm(exact),exact_path_delta=mm(exact-ref[k]),reg_path_delta=mm(reg-ref[k]))
if __name__=='__main__':
    with open(root/'block_audit.csv','w') as f:
        w=None
        for i in CASES:
            for row in run(i):
                if w is None:w=csv.DictWriter(f,fieldnames=row);w.writeheader()
                w.writerow(row)
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
