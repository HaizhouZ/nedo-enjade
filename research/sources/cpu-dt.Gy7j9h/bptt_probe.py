from rl_cpu import *
from rl_cpu import run_with_history as run
case=test_ids[seed]
pars=tuple(actor.parameters())
def grad(y):return torch.cat([x.flatten() for x in torch.autograd.grad(y,pars)]).double()
@torch.enable_grad()
def probe(q,start,i,hz,t):
    if t not in (0,3,7):return
    e,p,s=start
    for hist in (['carry','zero','grad','dx'] if t else ['carry']):
        state=(e,p if hist in ('carry','grad') else p*0,s if hist in ('carry','dx') else s*0)
        results={};grads={}
        for length in ([1,3,5,12] if hist in ('carry','zero') else [1,3]):
            st=state;loss=0;gs=[];G=0;ratios=[0.]*3
            for k in range(12):
                st=step(q,st,k)
                if k==0:first=st[2]
                c=cost(q,st[0]);loss=loss+gamma**k*c
                G+=gamma**k*c.item()
                if k==0:c0=c.item()
                if length==12 and k in (2,4,11):
                    back=torch.autograd.grad(c,first,retain_graph=True)[0]
                    direct=q.grad(st[0].detach())
                    ratios[(2,4,11).index(k)]=(back.double().norm()/direct.double().norm()).item()
                if (k+1)%length==0 or k==11:
                    gs.append(grad(loss));loss=0;st=detach(st)
            g=sum(gs);grads[length]=g
            if length==1:ref=st[0];refG=G
            # Floating point deviations due to manually differentiable feature path.
            diff=error(st[0]-ref)
            results[length]=[G,c.item(),c0,error(st[0]),g.norm().item(),g.norm().item()/sum(float(v.norm()) for v in gs),diff,*ratios]
        for l,g in grads.items():
            w.writerow([model,i,hz,t,hist,l,*results[l],float(g.norm()/grads[1].norm()),cosine(g,grads[1]),cosine(g,grads.get(12,g))])
        file.flush()
with torch.no_grad(),open(out.with_suffix('.csv'),'w') as file:
    w=csv.writer(file);w.writerow('model case hz frame hist L G Q Q1 mm norm coherence diff back3 back5 back12 ratio cos1 cos12'.split())
    for model in ('short0','short1','base'):
        actor.load_state_dict(net.state_dict() if model=='base' else torch.load(root/'rl'/(model+'.pt'),map_location='cpu',weights_only=True)['actor'])
        for hz in rates: run(case,hz,1.23+case*.71,8,hook=probe)
print('done')
