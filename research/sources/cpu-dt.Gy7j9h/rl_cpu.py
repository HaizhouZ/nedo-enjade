"""CPU, deterministic actor gradient through 3 solves + MC cost critic. One frame = one episode."""
from learn_fit import *
from scipy.sparse.linalg import factorized
from functools import lru_cache
mode,seed=sys.argv[2],int(sys.argv[3])
torch.manual_seed(370+seed)
out=root/'rl'/f'{mode}{seed}'
gamma=.95
K=12
train_ids=(0,1,16,19)
test_ids=(4,17,20,21,26,45)
rates=(30,60,120,300)
actor=copy.deepcopy(net).eval()
opts=optims(actor,1e-4)
critic=torch.nn.Sequential(torch.nn.Linear(6,32),torch.nn.SiLU(),torch.nn.Linear(32,32),torch.nn.SiLU(),torch.nn.Linear(32,1),torch.nn.Sigmoid())
opt=torch.optim.Adam(critic.parameters(),lr=.004)
@lru_cache(None)
def obj(i):return Membrane(i)
@lru_cache(None)
def make(i,hz):
    q=Problem(obj(i),hz);q.solve=factorized(q.H.tocsc());q.hz=hz
    return q
def cost(q,e):
    return (e*Action.apply(e,q.H)).sum()*.5
def step(q,st,k):
    if k:return q.step(st,actor)
    e,p,s=st;g=q.grad(e);d=q.direction(actor,g,p,s)
    u,v,sec=projected_basis(d,torch.zeros_like(s))
    dx=projected_step(u,v,sec,g,Action.apply(u.detach(),q.H),Action.apply(v.detach(),q.H))
    return e+dx.double(),g,dx
def feats(q,st,c,n):
    e,p,s=st;g=q.grad(e);d=q.diag
    def log(x):return torch.log(x.clamp_min(1e-18)).clamp(-18,18)/4
    return torch.stack([log((g*g/d).sum()/c), log((s*s*d).sum()/c),log((p*p/d).sum()/c),
        log((e*e*torch.from_numpy(q.mass).view_as(e)).sum()/c),c.new_tensor(math.log2(q.hz/120)/2),c.new_tensor(n/K)]).float()
def horizon(n):return (1-gamma**n)/(1-gamma)
def run(i,hz,phase,T,train=False,collect=False,hook=None,*,carry_solver_history=False,step_fn=None,inertia_hook=None):
    """Advance physical state online. Old solver observations are opt-in for ablations."""
    advance=step if step_fn is None else step_fn
    q=make(i,hz);mesh=q.obj
    x=mesh.e.copy();v=np.zeros_like(x);ref=x.copy();rv=v.copy()
    _,p,s=q.start()
    coord=mesh.target;xy=(coord-coord.min(0))/np.maximum(np.ptp(coord,axis=0),1e-6)
    a,b=xy[:,0],xy[:,1]
    wave=np.stack([np.sin(2*np.pi*a+phase),np.cos(np.pi*b-phase),np.cos(np.pi*(a+b)+phase)],1).ravel()
    wave2=np.roll(wave.reshape(-1,3),1,axis=1).ravel()
    rows=[];pairs=[];previous_predictor=None
    for t in range(T):
        tm=t/hz
        acc=2*(wave*np.cos(12*tm+phase)+wave2*np.sin(17*tm+phase))
        if inertia_hook is not None:
            predictor=x+v/hz+acc/hz**2
            inertia_hook(None if previous_predictor is None else predictor-previous_predictor)
            previous_predictor=predictor
        def exact(x,v):return q.solve(q.mass*(x+v/hz+acc/hz**2))
        target=exact(x,v);newref=exact(ref,rv);rv=(newref-ref)*hz;ref=newref
        if t and not carry_solver_history:
            p,s=torch.zeros_like(p),torch.zeros_like(s)
        st=(torch.from_numpy(x-target).view(1,-1,3),p,s)
        if hook is not None:hook(q,st,i,hz,t)
        vals=[];features=[];loss=0
        for k in range(K):
            st=advance(q,st,k);c=cost(q,st[0]);n=K-k-1
            vals.append(float(c.detach()))
            if collect or mode in ('critic','stop') and train:
                f=feats(q,st,c,n)
                features.append(f.detach())
            if train:
                loss=loss+gamma**k*c
                if n==0 or mode=='one' or (mode!='full' and (k+1)%3==0):
                    if n and mode in ('critic','constant','stop'):
                        frac=critic(f).squeeze() if mode in ('critic','stop') else .5
                        if mode=='stop':frac=frac.detach()
                        loss=loss+gamma**(k+1)*c*horizon(n)*frac
                    (loss/T).backward()
                    st=detach(st);loss=0
        e,p,s=detach(st);newx=target+e.numpy().ravel();v=(newx-x)*hz;x=newx
        assert np.isfinite(x).all()
        G=0.
        for j in reversed(range(K)):
            n=K-j-1
            if n and (collect or mode in ('critic','stop') and train):
                pairs.append((features[j],G/(vals[j]*horizon(n)+1e-35)))
            G=vals[j]+gamma*G
        rows.append([i,hz,t,G,vals[-1],error(e),mm(x-ref),mm(v-rv)])
    return rows,pairs
def fit(pairs,reps):
    critic.requires_grad_(True)
    x=torch.stack([a for a,b in pairs]);y=torch.tensor([b for a,b in pairs],dtype=torch.float32)
    for _ in range(reps):
        loss=(critic(x).flatten()-y).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    critic.requires_grad_(False)
    return float(loss.detach())
def schedule(seed,N):
    rng=np.random.default_rng(seed)
    items=[(i,h) for h in rates for i in train_ids]
    for j in range(N):
        if j%16==0:rng.shuffle(items)
        yield *items[j%16],rng.uniform(-np.pi,np.pi)
def run_with_history(*args,**kw):
    # Only for reproducing older carry/reset comparisons and their reference states.
    return run(*args,carry_solver_history=True,**kw)

if __name__=='__main__':
    out=root/'frame_only'/f'{mode}{seed}'
    out.parent.mkdir(exist_ok=True)
    if mode not in ('base','jac'):
        buf=[]
        if mode in ('critic','stop'):
            with torch.no_grad():
                for args in schedule(900+seed,16):buf.extend(run(*args,3,collect=True)[1])
            fit(buf,200)
        for j,args in enumerate(schedule(100+seed,80)):
            rows,pairs=run(*args,3,train=True)
            norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            update(opts,actor)
            if mode in ('critic','stop'):
                buf=(buf+pairs)[-528:]
                mse=fit(buf,12)
            if j%10==0:print(j,args[:2],float(norm),rows[-1][5],mse if mode in ('critic','stop') else '',flush=True)
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict()),out.with_suffix('.pt'))
    if mode=='jac':actor='jac'
    with torch.no_grad(),open(out.with_suffix('.csv'),'w') as file:
        w=csv.writer(file);w.writerow('i hz frame G Q mm drift velocity'.split())
        scores=[]
        for i in test_ids:
            for hz in rates:
                rows,pairs=run(i,hz,1.23+i*.71,8,collect=mode in ('critic','stop'))
                w.writerows(rows);file.flush()
                if pairs:
                    for a,b in pairs:scores.append([critic(a).item(),b])
        if scores:
            a,b=np.array(scores).T
            print('MC factor RMSE vs constant',np.mean((a-b)**2)**.5,np.mean((.5-b)**2)**.5)
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
    print('done')
