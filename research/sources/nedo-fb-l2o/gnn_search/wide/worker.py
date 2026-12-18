import os
for var in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[var]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys,resource,multiprocessing as mp,time,hashlib
from pathlib import Path
import torch
from measure import evaluate
torch.set_num_threads(1)
def available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
def cores():
    cpus={}
    for i in sorted(os.sched_getaffinity(0)):
        p=Path(f'/sys/devices/system/cpu/cpu{i}/topology')
        cpus.setdefault(((p/'physical_package_id').read_text(),(p/'core_id').read_text()),i)
    return list(cpus.values())[:max(1,(available()-16384)//1536)]
def start(cpus):
    os.sched_setaffinity(0,[cpus[(mp.current_process()._identity[-1]-1)%len(cpus)]])
    os.nice(7)
    size=int(Path('/proc/self/statm').read_text().split()[0])*4096
    maxvm=size+1536*1024**2
    resource.setrlimit(resource.RLIMIT_AS,(maxvm,maxvm))
def run(task):
    if available()<16384:raise RuntimeError('low memory')
    t=time.monotonic()
    out=evaluate(task['spec'])
    return {**task,**out,'sec':time.monotonic()-t,'core':next(iter(os.sched_getaffinity(0))),
            'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
if __name__=='__main__':
    name=sys.argv[1]
    tasks=json.load(open(name+'.json'))
    if available()<18000:raise RuntimeError('headroom')
    cpus=cores()
    with mp.get_context('fork').Pool(len(cpus),initializer=start,initargs=(cpus,)) as pool,open(name+'.jsonl','w') as f:
        for row in pool.imap_unordered(run,tasks,chunksize=1):
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
    print(name,len(tasks),len(cpus),available())
