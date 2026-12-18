import rl_cpu as env
from rl_cpu import *
from rl_cpu import run_with_history as run
def mask(q,state,k):
    e,p,s=state
    if k==0:state=(e,p if hist in ('grad','carry') else p*0,s if hist in ('dx','carry') else s*0)
    return step(q,state,k)
env.step=mask
actor.load_state_dict(torch.load(root/'rl'/f'short{seed}.pt',map_location='cpu',weights_only=True)['actor'])
with torch.no_grad(),open(out.with_suffix('.csv'),'w') as file:
    w=csv.writer(file);w.writerow('hist i hz frame G Q mm drift velocity'.split())
    for i in test_ids:
        for hz in rates:
            for hist in ['zero','grad','dx']:
                rows,_=run(i,hz,1.23+i*.71,8)
                w.writerows([[hist,*r] for r in rows]);file.flush()
print('done')
