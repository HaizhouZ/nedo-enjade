"""Independent stress experiment. Same mutation code, wide relative scales.
No weight fitting and no sampled coefficients in the design matrix test."""
import os, json, sys, multiprocessing as mp
from pathlib import Path
from explore import init,available
import numpy as np

def check(path):
    env={}
    exec(compile(path.read_text(),str(path),'exec'),env)
    fuse,chan,c=env['fuse'],env.get('channels'),env['SPEC']
    # Derivatives away from the joint origin. Include aligned and transverse inputs.
    scale=np.geomspace(1e-8,1e8,1401)
    x=np.zeros((len(scale),3))
    h=np.zeros_like(x)
    x[:,0]=scale
    lip=[0.,0.]
    for a in [0,1e-4,.12,.5,1.,1.5707963268,2.6,3.1415926535]:
        h[:,0],h[:,1]=np.cos(a),np.sin(a)
        for arg in (0,1):
            eps=1e-5*np.maximum(1,scale)[:,None]
            J=[]
            for v in np.eye(3):
                dv=v*eps
                diff=(fuse(x+dv,h)-fuse(x-dv,h)) if arg==0 else (fuse(x,h+dv)-fuse(x,h-dv))
                J.append(diff/(2*eps))
            lip[arg]=max(float(np.linalg.svd(np.stack(J,-1),compute_uv=False).max()),lip[arg])
    eig={}
    for regime in ['balanced','past_large','past_small','near_parallel','persist','collapsed','cold','reverse']:
        rng=np.random.default_rng(31415)
        G=0
        for i in range(48):
            n=19
            A=np.triu(rng.random((n,n))<0.18,1).astype(float);A=A+A.T
            q=rng.dirichlet(np.ones(3),size=n)
            x,p,t=rng.normal(size=(3,n,3))
            if regime=='cold':p=x*0;t=x*0
            if regime=='reverse':p=-x;t=-x
            if regime=='collapsed': p=x;t=x
            if regime=='near_parallel':p=x+1e-3*p;t=x+1e-3*t
            if regime=='past_large':p=p*1000;t=t*1000
            if regime=='past_small':p=p*.001;t=t*.001
            if regime=='persist':
                p=p*10.**rng.uniform(-4,4,(n,1))
                t=t*10.**rng.uniform(-4,4,(n,1))
            if 'route' in env:
                X=env['route'](A,q,x,p,t)
            else:
                V,f,P,z=chan(A,q,x,p,t)
                local=(V[:,:,None,:]*f[:,None,:,None]).reshape(n,-1,3)
                X=np.concatenate([local,(P@local.reshape(n,-1)).reshape(local.shape)],axis=1)
            J=X.transpose(0,2,1).reshape(n*3,-1)
            G=G+(J.T@J)/(x*x).sum()
        lam=np.linalg.eigvalsh(G)
        eig[regime]=dict(rank=int(sum(lam>lam[-1]*1e-10)),ratio=float(max(lam[0],0.)/lam[-1]),min=float(lam[0])/48)
    return dict(id=path.stem,trials=48,lip_x=lip[0],lip_h=lip[1],spectra=eig)
if __name__=='__main__':
    which=sys.argv[1]
    slots={}
    for i in sorted(os.sched_getaffinity(0)):
        p=Path(f'/sys/devices/system/cpu/cpu{i}/topology')
        slots.setdefault(((p/'physical_package_id').read_text(),(p/'core_id').read_text()),i)
    cores=list(slots.values())[:max(1,(available()-16384)//768)]
    if available()<17408:raise RuntimeError('memory guard')
    files=sorted(Path('.').glob('epoch[01234]/*.py'))
    files=[f for i,f in enumerate(files) if (i%5<2)==(which=='local')]
    with mp.get_context('fork').Pool(len(cores),init,(cores,)) as pool,open(f'stress-{which}.jsonl','w') as f:
        for r in pool.imap(check,files):print(json.dumps(r),file=f)
    print(which,len(files),available(),flush=True)
