from rl_cpu import *
from rl_cpu import run_with_history as run
import rl_cpu as env
tr=sys.argv[4];tag=mode+str(seed)+tr
def clear(q,st,k):return step(q,(st[0],*q.start()[1:]) if k==0 else st,k)
with torch.no_grad(),open(root/'history_x'/(tag+'.csv'),'w') as f:
    w=csv.writer(f);w.writerow('dist mode seed train case prefix obs k mm Q force'.split())
    for dist in ['warm30','warm_ab']:
        if dist=='warm_ab' and tr=='carry':
            weights=torch.load(root/'rl'/f'{mode}{seed}.pt',map_location='cpu',weights_only=True)['actor']
        else:weights=torch.load(root/dist/(tag+'.pt'),map_location='cpu',weights_only=True)
        actor.load_state_dict(weights)
        assert all(torch.equal(v,weights[n]) for n,v in actor.state_dict().items())
        prev={(int(r['i']),int(r['k'])):float(r['mm']) for r in csv.DictReader(open(root/dist/(tag+'.csv'))) if r['frame']=='4' and r['hz']=='30'}
        for i in test_ids:
            q=make(i,30)
            for prefix in ('carry','reset'):
                env.step=step if prefix=='carry' else clear
                def hook(q,start,i,hz,t):
                    if t!=3:return
                    assert start[1].norm()>0 and start[2].norm()>0
                    for obs in ('carry','reset'):
                        st=start if obs=='carry' else (start[0],*q.start()[1:])
                        for k in range(201):
                            if k in (0,1,12,50,100,200):
                                e=st[0]
                                if prefix==obs==tr:assert abs(error(e)-prev[i,k])<1e-9
                                w.writerow([dist,mode,seed,tr,i,prefix,obs,k,error(e),q.energy(e),float(rms(q.grad(e)))])
                            if k<200:st=step(q,st,k)
                run(i,30,1.23+i*.71,4,hook=hook)
                f.flush()
            print(dist,i,flush=True)
assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
print('done')
