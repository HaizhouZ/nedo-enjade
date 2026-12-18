"""A frozen-output intervention without feeding counterfactuals to any simulator."""
from results import arms, targets, pct, P, csv, math, save
import sys
def measure(arm,k):
    f=P(f'jobs/{arm}/proposals/weights_{k:06}.csv')
    if not f.exists():return None
    data={}
    for row in csv.DictReader(f.open()):
        data[int(row['frame']),int(row['outer'])]=row
    vals=[]
    for frame in range(605,1201,10):
        if (frame,2) not in data: continue
        a,b=data[frame,1],data[frame,2]
        s1,s2,u1,u2=[[float(r[p]) for p in columns] for r,columns in [(a,('sx_mm','sy_mm','sz_mm')),(b,('sx_mm','sy_mm','sz_mm')),(a,('ux','uy','uz')),(b,('ux','uy','uz'))]]
        rho=.5 if arm in ["half","both"] else .95 if arm in ['combined','forget'] else 1.
        if not all(v>0 and math.isfinite(v) for v in s1+s2):continue
        z=[math.log(y/.1)-rho*math.log(x/.1) for x,y in zip(s1,s2)]
        def peak(u,s):return max(x*y for x,y in zip(u,s))
        def blend(r):return [.1*math.exp(zi+r*math.log(x/.1)) for zi,x in zip(z,s1)]
        actual=peak(u2,s2)
        assert math.isclose(actual,max(float(b[l]) for l in ('dx_mm','dy_mm','dz_mm')),abs_tol=1e-5,rel_tol=5e-6)
        vals.append(dict(frame=frame,first_mm=peak(u1,s1),second_mm=actual,second_with_s1_mm=peak(u2,s1),second_with_u1_mm=peak(u1,s2),second_rho0_mm=peak(u2,blend(0)),second_rho1_mm=peak(u2,blend(1)),z2_max=max(z),max_move_mm=float(b['move_mm']),edge_ratio=float(b['edge_ratio']),motion_ratio=float(b['move_ratio'])))
    if not vals:return dict(arm=arm,step=k,n=0)
    out=P(f'jobs/{arm}/proposals/paired_{k:06}.csv')
    save(out,vals)
    return dict(arm=arm,step=k,n=len(vals),**{l:pct([r[l] for r in vals]) for l in vals[0] if l!='frame'})
if __name__=='__main__':
    rows=[]
    for arm in (sys.argv[1:] or arms):
        for k in targets:
            rec=measure(arm,k)
            if rec:rows.append(rec)
    if not sys.argv[1:]:save('paired_proposals.csv',rows)
    for r in rows:print({k:round(v,4) if type(v)==float else v for k,v in r.items()})
