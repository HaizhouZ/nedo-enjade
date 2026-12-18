from rl_cpu import *
from rl_cpu import run_with_history as run
models={}
for m in ['one','short','constant','critic','stop','full']:
    models[m]=torch.load(root/'rl'/f'{m}{seed}.pt',map_location='cpu',weights_only=True)['actor']
actor.load_state_dict(models['short'])
def test(q,st,i,hz,t):
    if t not in [0,3,7]:return
    for name,weights in models.items():
        actor.load_state_dict(weights)
        G=0;state=st
        for k in range(K):
            state=step(q,state,k)
            c=cost(q,state[0]).item()
            G+=gamma**k*c
        w.writerow([name,seed,i,hz,t,G,c,error(state[0])])
    actor.load_state_dict(models['short'])
with torch.no_grad(),open(out.with_suffix('.csv'),'w') as f:
    w=csv.writer(f);w.writerow('mode seed i hz frame G Q mm'.split())
    for i in test_ids:
        for hz in rates:run(i,hz,1.23+i*.71,8,hook=test)
print('done')
