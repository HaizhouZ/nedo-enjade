"""CPU diagnostic on the same 350k EMA and quadratic equilibrium tangents."""
from nonlinearity import (Membrane, compile_cpu, tensor, evaluate, projected_basis, projected_step,
                          torch, np, sp, mm, CASES, HZ, mp, root, sys, csv, math)
from scipy.linalg import eigh

METHODS = ('smcg','exact1','exact5','exact_all','jac_smcg','pcg')
dest=root/'conjugacy'
dest.mkdir(exist_ok=True)

def spectrum(obj):
    # Decompose K phi = lambda M phi once. K+hz^2 M shares this basis.
    inv=sp.diags(obj.mass**-.5)
    K=(inv@obj.K@inv).tocsr()
    K.eliminate_zeros()
    n,labels=sp.csgraph.connected_components(K,directed=False)
    blocks=[]
    for j in range(n):
        ix=np.flatnonzero(labels==j)
        L=K[ix,:][:,ix].toarray(order='F')
        w,V=eigh(L,driver='evd',overwrite_a=True,check_finite=False)
        assert w.min()>-obj.lam*1e-9
        w[w<obj.lam*1e-10]=0
        blocks.append((ix,w,V))
    return blocks

def bands(obj, blocks, hz, path):
    # Physical energy by translation and successive decades of elastic eigenvalues.
    mx=np.sqrt(obj.mass)[:,None]*path.T
    energy=np.zeros((len(path),5))
    for ix,w,V in blocks:
        coeff=V.T@mx[ix]
        b=np.searchsorted([0.,.001,.01,.1],w/obj.lam,side='left')
        np.add.at(energy.T,b,.5*(w+hz**2)[:,None]*coeff**2)
    return energy

@torch.inference_mode()
def trajectory(obj,hz,method):
    mass=obj.mass*hz**2
    e=obj.e.copy()
    g,H=evaluate(obj,e,0.,mass,1.)
    D=H.diagonal()
    last=torch.zeros_like(tensor(e)); prev=last.clone()
    ctx=torch.full_like(last[:,:,:1],math.log2(120/hz)/2)
    graph=obj.graph
    path=[e.copy()]
    Q=[];HQ=[]
    r=-g;z=r/D;p=z.copy()
    for k in range(50):
        if method=='pcg':
            hp=H@p
            rz=r@z
            a=rz/(p@hp)
            step=a*p
            r=r-a*hp
            z=r/D
            p=z+(r@z)/rz*p
        else:
            gt=tensor(g)
            d=tensor(-g/D) if method=='jac_smcg' else infer(gt,prev,last,ctx,tensor(D),graph.neighbors,graph.row_ptr)
            if method in ('smcg','jac_smcg'):
                u,v,second=projected_basis(d,last)
                mul=lambda q:tensor(H@q.numpy().ravel())
                step=projected_step(u,v,second,gt,mul(u),mul(v)).numpy().ravel().astype(float)
            else:
                # Modified Gram-Schmidt twice, using A-normalized earlier directions.
                # Exact step in the new conjugate direction, FP64, no ridge.
                depth={'exact1':1,'exact5':5,'exact_all':50}[method]
                q=d.numpy().ravel().astype(float)
                for _ in range(2):
                    for qi,hqi in zip(Q[-depth:],HQ[-depth:]):
                        q-=qi*(hqi@q)
                hq=H@q
                scale=np.sqrt(q@hq)
                assert scale>1e-25
                q/=scale; hq/=scale
                Q.append(q);HQ.append(hq)
                step=-q*(q@g)
            prev=gt;last=tensor(step)
        e=e+step
        g=obj.K@e+mass*e
        path.append(e.copy())
    return H,np.stack(path)

def process(i):
    obj=Membrane(i)
    blocks=spectrum(obj)
    rows=[];arrays={}
    for hz in HZ:
        for method in METHODS:
            H,path=trajectory(obj,hz,method)
            S=np.diff(path,axis=0)
            G=S@(H@S.T)
            lengths=np.sqrt(np.diag(G))
            assert lengths.min()>0
            C=G/lengths[:,None]/lengths[None,:]
            E=.5*np.einsum('ij,ij->i',path,(H@path.T).T)
            B=bands(obj,blocks,hz,path)
            np.testing.assert_allclose(B.sum(1),E,rtol=2e-8,atol=1e-20)
            assert np.all(np.diff(E)<E[0]*1e-10)
            arrays[f'{hz}_{method}']=C
            for k in range(1,51):
                row=dict(frame=i,hz=hz,method=method,k=k,mm=mm(path[k]),
                         shape=mm(path[k].reshape(-1,3)-path[k].reshape(-1,3).mean(0)),
                         energy=E[k],step=mm(S[k-1]),step_energy=G[k-1,k-1]/2)
                for lag in (1,2,3,4,5,8,10,15,20):
                    row[f'lag{lag}']=abs(C[k-1,k-1-lag]) if lag<k else np.nan
                if k>1:
                    c=C[k-1,:k-1]
                    row['overlap']=c@np.linalg.lstsq(C[:k-1,:k-1],c,rcond=1e-11)[0]
                else: row['overlap']=0.
                for j,name in enumerate(('translation','lowest','low','mid','high')):
                    row[name]=B[k,j]
                    row[name+'_delta']=B[k,j]-B[k-1,j]
                rows.append(row)
    np.savez_compressed(dest/f'gram-{i}.npz',**arrays)
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
    print('case',i,'done',flush=True)
    return rows

if __name__=='__main__':
    infer=compile_cpu()
    with mp.get_context('fork').Pool(4) as pool,open(dest/'steps.csv','w') as f:
        w=None
        for rows in pool.imap_unordered(process,CASES):
            if w is None:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader()
            w.writerows(rows);f.flush()
