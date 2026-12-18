"""Measure mass-projection properties on actual fixed trials without changing the proposal."""
from sphere60 import build_world,source,fb,torch,np,Path,sys
from training.nedo_fb import model
import csv,math,statistics
@torch.no_grad()
def main(tag):
    w,probe,net=build_world(tag,np.load("../contact3/rollout/PCG5x8_settled.npz")["q"])
    initial=np.load(source)["initial"]
    data=torch.empty(8,device="cuda")
    input_gradient=torch.empty((1,w.n,3),device="cuda")
    update=torch.empty_like(input_gradient)
    saved=model.projected_update
    def inspect(p,g,D,beta):
        d=saved(p,g,D,beta)
        step10=saved(p*10,g,D,beta)
        abs10=(d-step10).abs().max()
        ratio=abs10/(d.abs().max().clamp_min(1e-30))
        rg=(p*g).sum()
        err=((p*(g+D*d)).sum()-(1-beta.squeeze())*rg).abs()/rg.abs().clamp_min(1e-30)
        # With cold observations, doubling g leaves normalized features intact.
        double=(saved(p,2*g,D,beta)-2*d).abs().max()
        data.copy_(torch.stack([beta.squeeze(),abs10,ratio,err,double,d.norm(dim=-1).max(),(g*d).sum(),(d*d*D).sum()]))
        input_gradient.copy_(g)
        update.copy_(d)
        return d
    model.projected_update=inspect
    rows=[]
    try:
        for j,k in enumerate(range(605,1201,10)):
            probe.prepare(k)
            w.prepare([0],[0])
            assert np.max(np.abs(w.backend.trials[0][:w.n].cpu().numpy()-initial[j]))<1e-6
            for t in range(1,16):
                ok,_,post,pre=w.run([0],train=False)
                row=dict(frame=k,outer=t,valid=bool(ok[0]),geometry_failed=w.geometry_failed,pre_N=pre[0],post_N=post[0] if ok[0] else None)
                row.update(zip("beta abs10_m rel10 proj_error double_error_m peak_m slope_J inertia_J".split(),data.tolist()))
                if ok[0] and row['inertia_J']>0:
                    row['secant_ratio']=float(((-w.force()-input_gradient)*update).sum())/row['inertia_J']
                    row['beta_times_ratio']=row['beta']*row['secant_ratio']
                rows.append(row)
                if not ok[0]:break
    finally:
        model.projected_update=saved
    f=Path(tag).stem
    with open('logs/audit_'+f+'.csv','w') as a:
        out=csv.DictWriter(a,fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
        out.writeheader()
        out.writerows(rows)
    print(f,'rows',len(rows),'15 valid',sum(x['outer']==15 and x['valid'] for x in rows),'geometry failures',sum(x['geometry_failed'] for x in rows))
    print('max errors', {k:max(r[k] for r in rows) for k in ('abs10_m','rel10','proj_error','double_error_m')})
    for t in (1,2,5,15):
        ok=[x for x in rows if x['outer']==t and x['valid'] and 'secant_ratio' in x]
        if ok:print(t,len(ok),'projected reversal',sum(x['beta_times_ratio']>1 for x in ok),{k:float('%.5g'%statistics.median(x[k] for x in ok)) for k in ('beta','secant_ratio','beta_times_ratio','pre_N','post_N','peak_m')})
if __name__=="__main__":
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        for tag in sys.argv[1:]:main(tag)
