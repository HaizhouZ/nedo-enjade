"""CPU-only deterministic counterexample search. Weight draws are probes, never parents."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,resource,json,time,hashlib,multiprocessing as mp
from pathlib import Path
from space import np,apply,parameters,signature,configs,proof_gates

def available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024

def init(cores):
    cpu=cores[(mp.current_process()._identity[-1]-1)%len(cores)]
    os.sched_setaffinity(0,[cpu])
    resource.setrlimit(resource.RLIMIT_AS,(768<<20,768<<20))
    os.nice(8)
def err(x,y):return float(np.linalg.norm(x-y)/max(1e-24,np.linalg.norm(y)))
def norm(x):return np.linalg.norm(x,axis=-1).max()
def probe(c):
    if available()<16384:raise RuntimeError('Pause with less than 16 GiB headroom')
    rng=np.random.default_rng(7521)
    tests=[0.,0.,0.,0.,0.,1e10,0.,0.,0.,0.]
    for rep in range(24):
        n=(7,13,31,49)[rep%4]
        A=rng.uniform(size=(n,n))<2./n
        A=(A|A.T).astype(float);np.fill_diagonal(A,0.)
        if rep%3==0:A[0,1:]=1;A[1:,0]=1
        if rep%5==0:A[-1]=0;A[:,-1]=0
        q=10**rng.uniform(-2,3,(n,3));k=q.sum(-1,keepdims=True)
        b,h,s=rng.normal(size=(3,n,3))
        b=b*k; h=h*k
        scale=10**rng.uniform(-4,4); m=10**rng.uniform(-4,4)
        W=parameters(c,rng)
        F=lambda *xs:apply(c,W,*xs)
        d=F(A,q,b,h,s)
        perm=rng.permutation(n)
        Q=np.linalg.qr(rng.normal(size=(3,3)))[0]
        tests[0]=max(tests[0],err(F(A,q/scale**2,b/scale,h/scale,s*scale),d*scale))
        tests[1]=max(tests[1],err(F(A,q*m,b*m,h*m,s),d))
        tests[2]=max(tests[2],err(F(A[perm][:,perm],q[perm],b[perm],h[perm],s[perm]),d[perm]))
        tests[3]=max(tests[3],err(F(A,q,b@Q,h@Q,s@Q),d@Q))
        tests[4]=max(tests[4],float(norm(F(A,q,0*b,h,s))))
        v=rng.normal(size=b.shape)
        db=(b if rep%2 else v*k*scale)
        comp=F(A,q,b+db,h,s)
        def size(x):return np.linalg.norm(x) if c['aggregate']=='symmetric' else norm(x)
        gain=size(comp-d)/size(db/k)
        tests[5]=min(tests[5],gain)
        tests[6]=max(tests[6],gain)
        tests[7]=max(tests[7],float(size(d-F(A,q,b,h,s+1e-5*v))/size(1e-5*v)))
        tests[8]=max(tests[8],float(size(F(A,q,b,h,s)-F(A,q,b,-h,-s))/size(b/k)))
        tests[9]=max(tests[9],float(size(F(A,q,b,1e-9*h,1e-9*s)-F(A,q,b,0*h,0*s))/size(b/k)))
    names=['length','energy','reindex','axes','zero','gain_min','gain_max','past_gain','adapt','small_history']
    return dict(name=signature(c),spec=c,violations=proof_gates(c),**dict(zip(names,map(float,tests))),pid=os.getpid(),core=next(iter(os.sched_getaffinity(0))),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main():
    name,which=sys.argv[1:3]
    cores={}
    for i in sorted(os.sched_getaffinity(0)):
        p=Path(f'/sys/devices/system/cpu/cpu{i}/topology')
        cores.setdefault(((p/'physical_package_id').read_text(),(p/'core_id').read_text()),i)
    cpus=list(cores.values())[:max(1,(available()-16384)//768)]
    if available()<17408:raise RuntimeError('memory guard')
    jobs=configs() if name=='first' else json.load(open(name+'.json'))
    jobs=[x for i,x in enumerate(jobs) if (i%5<2)==(which=='local')]
    dest=Path(f'{name}-{which}.jsonl')
    t=time.monotonic()
    print('ceiling',len(cpus),'jobs',len(jobs),flush=True)
    with mp.get_context('fork').Pool(min(len(jobs),len(cpus)),init,(cpus,)) as pool,dest.open('w') as f:
        for r in pool.imap(probe,jobs,chunksize=2):print(json.dumps(r,allow_nan=False),file=f)
    print('done',len(jobs),round(time.monotonic()-t,2),'s',available(),'MiB available',flush=True)
if __name__=='__main__':main()
