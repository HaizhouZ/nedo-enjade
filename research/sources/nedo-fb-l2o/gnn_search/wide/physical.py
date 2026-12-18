"""Reference CPU diagnostics, no rollout. Never uses the measured merit as architecture fitness."""
import json,torch
from capacity import create,Path,launch as _
from fixed_merit import soc,frozen
from worker import start,cores

def graph(rec):
    n=len(rec['b'])
    i,j=rec['edges']
    rows,cols=torch.cat((i,j)),torch.cat((j,i))
    deg=rows.bincount(minlength=n).clamp_min(1).double()
    return torch.sparse_coo_tensor(torch.stack([rows,cols]),(deg[rows]*deg[cols]).rsqrt(),(n,n),check_invariants=True).coalesce()
def audit(task):
    name,seed=task
    net=create(name,seed).eval()
    rows=[]
    for f in sorted(Path('../../feedback/raw').glob('*.pt')):
        rec=torch.load(f,weights_only=True,map_location='cpu')
        b=rec['b'].double()[None]
        q=rec['units'].double()[None];root=q.sum(-1,True).sqrt()
        inp=dict(gradient=-b,q=q,history=net.initial_history(b),P=graph(rec))
        with torch.no_grad():
            d=net(**inp)
            assert torch.equal(net(**dict(inp,gradient=-2*b)),2*d)
            x=b/root
            y=d*root
            raw=float((y-x).norm()/x.norm())
            cos=(y*x).sum()/x.norm()/y.norm()
            rho=float(y.norm()/x.norm())
            Q=frozen(rec,d[0])
            C=soc(rec,d[0])
            C0=soc(rec,d[0]*0)
            scores=[float(t) for t in (Q,C,C0,Q+C-C0)]
            assert all(map(__import__('math').isfinite,scores))
            rows.append(dict(id=f.stem,gain=rho,correction=raw,cos=float(cos),scores=scores))
    return dict(name=name,seed=seed,rows=rows)
if __name__=='__main__':
    import multiprocessing as mp
    cpus=cores()
    names=list(json.load(open('finalists.json')))
    tasks=[(name,seed) for name in names for seed in [2995,3142,7011]]
    with mp.get_context('fork').Pool(min(10,len(cpus)),initializer=start,initargs=(cpus,)) as pool,open('real.jsonl','w') as f:
        for r in pool.imap_unordered(audit,tasks):
            print(json.dumps(r),file=f,flush=True)
    print('done',len(tasks))
