"""Counterexample suite for local agent-written code; never loads weights or updates a parameter."""
import os, json, hashlib, sys, time, multiprocessing as mp
from pathlib import Path
from explore import init,available
import numpy as np

def size(x):
    return np.linalg.norm(x)
def err(x,y):
    return size(x-y)/max(1e-30,size(y))
def evaluate(path):
    if available()<16384:raise RuntimeError('memory pressure')
    code=Path(path).read_text()
    env={}
    exec(compile(code,path,'exec'),env)
    c=env['SPEC']
    net=env['policy']
    rng=np.random.default_rng(1408)
    equiv=rest=hist_gain=upper=work_error=coupled=adapt=leak=0.
    lower=mon=1.e9
    M=[]
    # Same generated problems for every individual. A test R^3 graph is not training data.
    for rep in range(96):
        n=(9,15,23,41,57,63)[rep%6]
        A=np.triu(rng.uniform(size=(n,n))<3/n,1).astype(float)
        A=A+A.T
        if rep%4==0:A[0,1:]=1.;A[1:,0]=1.
        if rep%3==0:A[-1]=0;A[:,-1]=0
        q=10.**rng.uniform(-2,3,(n,3));sqrt=np.sqrt(q.sum(-1,keepdims=True))
        x,p,t,v=rng.normal(size=(4,n,3))
        b=x*sqrt;h=p*sqrt; s=t/sqrt
        if 'route' in env:
            design=env['route'](A,q,b,h,s)
            W=rng.uniform(-1.,1.,size=design.shape[1])
            W[:3]=1/12+W[:3]/48
            W[3:12]/=96
            W[12:]/=288 if c['readout']=='cheb' else 96
        else:
            V,f,P,units=env['channels'](A,q,b,h,s)
            shape=(2,V.shape[1],f.shape[1])
            W=rng.uniform(-1.,1.,size=shape)
            own=W[0,0].copy()
            W/=48*(2*V.shape[1]-1)
            W[0,0]=1/12+own/48
        F=lambda b,h,s:net(W,A,q,b,h,s)
        d=F(b,h,s)
        L=10.**rng.uniform(-6,6);E=10.**rng.uniform(-5,5)
        perm=rng.permutation(n)
        O=np.linalg.qr(rng.normal(size=(3,3)))[0]
        equiv=max(equiv,err(net(W,A,q*E,b*E,h*E,s),d),
                  err(net(W,A,q/(L*L),b/L,h/L,s*L),d*L),
                  err(net(W,A[perm][:,perm],q[perm],b[perm],h[perm],s[perm]),d[perm]),
                  err(F(b@O,h@O,s@O),d@O))
        rest=max(rest,size(F(b*0,h,s)))
        db=(x if rep%2 else v*L)*sqrt
        du=db/sqrt
        dy=(F(b+db,h,s)-d)*sqrt
        lower=min(lower,size(dy)/size(du))
        upper=max(upper,size(dy)/size(du))
        mon=min(mon,(dy*du).sum()/size(du)**2)
        work_error=max(work_error,size(dy-du/12)/size(du))
        adapt=max(adapt,size((F(b,h,s)-F(b,-h,-s))*sqrt)/size(x))
        hist_gain=max(hist_gain,size((F(b,h,s+v/sqrt)-d)*sqrt)/size(v),size((F(b,h+v*sqrt,s)-d)*sqrt)/size(v))
        # Independent physical responses, with all parameters shared.
        if 'route' not in env:
            V2=(V[:,:,None,:]*f[:,None,:,None]).reshape(n,-1,3)
            Pa=(P@V2.reshape(n,-1)).reshape(V2.shape)
            design=np.concatenate([V2,Pa],1)*(units*sqrt)[:,None,:]
        X=design.transpose(0,2,1).reshape(3*n,-1)
        assert err((X@W.ravel()).reshape(n,3),d*sqrt)<1e-9
        M.append(X.T@X/size(x)**2)
        # Independent disconnected systems should not exchange motion.
        A2=A.copy();A2[:n//2,n//2:]=0;A2[n//2:,:n//2]=0
        b2=b.copy();b2[:n//2]=0
        leak=max(leak,size(net(W,A2,q,b2,h,s)[:n//2]))
        # A single vertex can receive messages from another.
        b3=b*0;b3[0]=b[0]
        coupled=max(coupled,size(net(W,A,q,b3,h,s)[1:]))
    G=sum(M)/len(M)
    eig=np.linalg.eigvalsh(G)
    rank=int((eig>eig[-1]*1e-10).sum())
    # Explicit two-node and tied-norm tests. A one-sided activation derivative jump
    # exposes a branch kink; no differentiation through a training objective.
    h=np.array([[1.,0.,0.]])
    x=np.array([[0.,1.,0.]])
    T=env['fuse']
    eps=1e-6
    kink=max(size(T((a+eps)*x,h)-2*T(a*x,h)+T((a-eps)*x,h))/eps for a in (0,1))
    reverse=err(T(x,-h),-T(x,h))
    fail=[]
    for label,bad in [('equivariance',equiv>1e-8),('rest',rest>1e-10),('response',lower<1/24-1e-10 or upper>1/8+1e-10 or mon<1/24-1e-10),
                      ('history',hist_gain>=1 or adapt<1e-10 or reverse>1e-9),('observability',rank!=len(G)),
                      ('cross_system',leak>1e-9),('mixing',coupled<1e-10),('disk',work_error>1/24+1e-9)]:
        if bad:fail.append(label)
    # Hard tests first. Prefer capturing both history channels, material, and a smooth
    # activation. Tie-break by normalized variation across observable parameter directions.
    safe=c['encoding']=='balanced' and c['aggregate'] in ('symmetric','balanced_mean') and c['context']!='squared' and c['unit']!='root4'
    if not safe:fail.append('no_uniform_disk_certificate')
    score=(0. if fail else 100.)+10*(c['history']=='both')+5*(c['context']=='material')+2*(kink<1e-4)+float(eig[0]/eig[-1])
    out=dict(id=Path(path).stem,spec=c,correct=not fail,failed=fail,score=score,dim=len(G),rank=rank,min_eig=eig[0],rel_min=eig[0]/eig[-1],gain_min=lower,gain_max=upper,disk_error=work_error,past_gain=hist_gain,eq_error=equiv,kink=kink,work_min=mon,leak=leak,core=next(iter(os.sched_getaffinity(0))),rss_kib=__import__('resource').getrusage(0).ru_maxrss)
    return out

if __name__=='__main__':
    name,which=sys.argv[1:]
    cpus={}
    for i in sorted(os.sched_getaffinity(0)):
        p=Path(f'/sys/devices/system/cpu/cpu{i}/topology')
        cpus.setdefault(((p/'physical_package_id').read_text(),(p/'core_id').read_text()),i)
    slots=list(cpus.values())[:max(1,(available()-16384)//768)]
    if available()<17408:raise RuntimeError('memory headroom')
    files=[str(f) for i,f in enumerate(sorted(Path(name).glob('*.py'))) if (i%5<2)==(which=='local')]
    with mp.get_context('fork').Pool(min(len(files),len(slots)),init,(slots,)) as pool,open(f'{name}-{which}.jsonl','w') as f:
        for row in pool.imap(evaluate,files):print(json.dumps(row,allow_nan=False),file=f)
    print('done',name,which,len(files),len(slots),available())
