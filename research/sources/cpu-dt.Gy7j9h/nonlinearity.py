"""Matched equilibrium tangents, manufactured solution e=0. CPU only."""
from hyper import (Membrane, Inference, compile_cpu, projected_basis, projected_step,
                   np, sp, mm, torch, root, sys, csv)
import math
import multiprocessing as mp

CASES = (0, 1, 4, 16, 17, 19, 20, 21, 26, 45)
HZ = (30, 60, 120, 240, 300, 480)
norm = np.linalg.norm

def evaluate(obj, e, alpha, mass, scale):
    # E_a(e) = e'Me/(2dt^2) + scale*(W(a e)-W(0)-a f(0)'e)/a^2.
    # Its a->0 limit is quadratic. Every a gives exactly the same Hessian at e=0.
    if alpha:
        f, K = obj.assemble(alpha * e)
        elastic = (f - obj.load) / alpha
    else:
        K = obj.K
        elastic = K @ e
    return mass*e + scale*elastic, K*scale + sp.diags(mass)

def tensor(x):
    return torch.from_numpy(x.reshape(1,-1,3)).float()

@torch.inference_mode()
def solve(i, obj, hz, alpha, mode):
    e = obj.e.copy()
    scale = (hz/300)**2 if mode.startswith('matched') else 1.
    ctx = 300 if mode.endswith('ctx300') else hz
    mass = obj.mass*hz**2
    graph = obj.graph
    context = torch.full_like(tensor(e)[:,:,:1],math.log2(120/ctx)/2)
    last = torch.zeros_like(tensor(e))
    prev = last.clone()
    g, H = evaluate(obj,e,alpha,mass,scale)
    rows = []
    for k in range(1,51):
        gt = tensor(g)
        args = gt,prev,last,context,tensor(H.diagonal()),graph.neighbors,graph.row_ptr
        direction = infer(*args)
        if k==1:
            torch.testing.assert_close(direction,Inference()(*args),rtol=1e-4,atol=1e-5)
        u,v,second = projected_basis(direction,last)
        mul = lambda q:tensor(H@q.numpy().ravel())
        last = projected_step(u,v,second,gt,mul(u),mul(v))
        prev = gt
        s = last.numpy().ravel().astype(float)
        post = e+s
        gn,Hn = evaluate(obj,post,alpha,mass,scale)
        pred = H@s
        rem = gn-g-pred
        # Keep tiny denominators out of the eta summaries.
        eta = norm(rem)/norm(pred) if norm(pred)>1e-10 else float('nan')
        xyz = post.reshape(-1,3)
        mean = xyz.mean(0)
        rows.append(dict(frame=i,hz=hz,mode=mode,ctx=ctx,alpha=alpha,k=k,
            kappa_star=1+scale*obj.lam/hz**2,mm=mm(post),step_mm=mm(s),
            translation_mm=norm(mean)*1000,shape_mm=mm(xyz-mean),eta=eta,
            prediction_norm=norm(pred),remainder_norm=norm(rem),force_rms=norm(gn)/np.sqrt(len(gn))))
        assert np.isfinite(post).all()
        e,g,H = post,gn,Hn
    return rows

def process(i):
    obj = Membrane(i)
    rows = []
    checks = []
    d = np.random.default_rng(42+i).standard_normal(obj.e.shape)
    d /= norm(d)
    for alpha in (0.,.25,.5,1.):
        fun = lambda x:evaluate(obj,x,alpha,obj.mass*60**2,1.)
        z,H = fun(obj.e*0)
        assert norm(z)==0 and norm((H-obj.K-sp.diags(obj.mass*60**2)).data)<1e-8
        g,H = fun(obj.e)
        fd = (fun(obj.e+1e-6*d)[0]-fun(obj.e-1e-6*d)[0])/2e-6
        err = norm(fd-H@d)/norm(fd)
        assert err<1e-6
        checks.append(err)
    for hz in HZ:
        for alpha in (0.,.25,.5,1.):
            rows.extend(solve(i,obj,hz,alpha,'physical'))
        if hz!=300:
            for alpha in (0.,1.):
                rows.extend(solve(i,obj,hz,alpha,'physical_ctx300'))
                rows.extend(solve(i,obj,hz,alpha,'matched'))
                rows.extend(solve(i,obj,hz,alpha,'matched_ctx300'))
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
    print(i,'max derivative discrepancy',max(checks),flush=True)
    return rows

if __name__=='__main__':
    infer = compile_cpu()
    with mp.get_context('fork').Pool(4) as pool,open(root/'nonlinearity.csv','w') as f:
        w = None
        for rows in pool.imap_unordered(process,CASES):
            if w is None:
                w = csv.DictWriter(f,fieldnames=rows[0])
                w.writeheader()
            w.writerows(rows)
            f.flush()
