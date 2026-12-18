from rl_cpu import *
from rl_cpu import run_with_history as run
import rl_cpu as env
dest=root/'warm_ab'
reset=sys.argv[4]=='reset'
tag=mode+str(seed)+sys.argv[4]
def clear(q,st,k):
    if k==0:st=(st[0],*q.start()[1:])
    return step(q,st,k)
if reset:
    env.step=clear
    with open(dest/(tag+'.train'),'w') as f:
        for j,args in enumerate(schedule(100+seed,80)):
            rows,_=run(*args,3,train=True)
            norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            update(opts,actor)
            print(j,float(norm),rows[-1][5],file=f,flush=True)
    torch.save(actor.state_dict(),dest/(tag+'.pt'))
    weights=copy.deepcopy(actor.state_dict())
else:weights=torch.load(root/'rl'/f'{mode}{seed}.pt',map_location='cpu',weights_only=True)['actor']
ref=torch.load(root/'rl'/'short0.pt',map_location='cpu',weights_only=True)['actor']
def evaluate(t,st):
    for k in range(201):
        if k in (0,1,5,12,20,30,50,75,100,150,200):
            e=st[0]
            w.writerow([mode,seed,sys.argv[4],i,hz,t,k,error(e),q.energy(e),float(rms(q.grad(e)))])
        if k<200:st=step(q,st,k)
with torch.no_grad(),open(dest/(tag+'.csv'),'w') as f:
    w=csv.writer(f);w.writerow('mode seed hist i hz frame k mm Q force'.split())
    for i in test_ids:
        for hz in (30,60):
            q=make(i,hz);args=(i,hz,1.23+i*.71,4)
            env.step=clear
            actor.load_state_dict(ref)
            states={}
            def keep(q,st,i,hz,t):
                if t in (0,3):states[t]=(st[0],*q.start()[1:])
            run(*args,hook=keep)
            actor.load_state_dict(weights)
            for t,st in states.items():evaluate(t,st)
            env.step=clear if reset else step
            def online(q,st,i,hz,t):
                if t==3:evaluate(4,(st[0],*q.start()[1:]) if reset else st)
            run(*args,hook=online)
            f.flush();print(i,hz,flush=True)
assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
print('done')
