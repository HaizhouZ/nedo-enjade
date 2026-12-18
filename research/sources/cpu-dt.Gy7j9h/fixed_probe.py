"""Same e and s at all dt. Report the Taylor defect before/after a tangent solve."""
from nonlinearity import *
from scipy.sparse.linalg import spsolve
def probes(i):
    obj=Membrane(i)
    e=obj.e
    # Same deterministic smooth+rough movement, shrink toward the exact solution.
    for frac in (.05,.25):
        s=-frac*e
        f,K=obj.assemble(e)
        fn,Kn=obj.assemble(e+s)
        rem=fn-f-K@s
        for hz in HZ:
            H=K+sp.diags(obj.mass*hz**2)
            # Translation is a null mode of the internal forces; their sum vanishes.
            response=spsolve(H,rem)
            assert norm(H@response-rem)<1e-7*norm(rem)
            yield dict(frame=i,hz=hz,step_mm=frac,defect=norm(rem),eta=norm(rem)/norm(H@s),
                       inverse_eta=norm(response)/norm(s),curvature_change=norm((Kn-K)@s)/norm(s)**2,
                       net_force_defect=norm(rem.reshape(-1,3).sum(0)))
with open(root/'probe_dt.csv','w') as f:
    w=None
    for i in CASES:
        for row in probes(i):
            if w is None:w=csv.DictWriter(f,fieldnames=row);w.writeheader()
            w.writerow(row)
assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
