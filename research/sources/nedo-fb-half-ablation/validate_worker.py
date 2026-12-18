"""Process complete, atomically published checkpoints while the trainer runs."""
from pathlib import Path
import time,sys,json,subprocess,csv,os,math,statistics,shutil
ref=Path('../nedo-fb-official-response/held/baseline')
def check_states(paths):
    data={}
    for path in paths:
        packet=json.loads(path.read_text())
        assert packet['hz']==300 and packet['iterations']==50
        for v in packet['records']:
            k=packet['seed'],v['family']
            if k not in data:data[k]=tuple(v[x] for x in ('clip','frame','fingerprint','target_sha','hz'))
            assert data[k]==tuple(v[x] for x in ('clip','frame','fingerprint','target_sha','hz'))
    assert len(data)==27
    return data
def paths(root,step):
    return [root/sub/f'{step:06d}.json' for sub in ('','seed7421','seed2511')]
def run_test(args):
    print('running',*args,flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
check=check_states(paths(ref,500000))
def work(root,step,w):
    os.environ["NEDO_ARM"]=root.name
    dest=root/'validation'/f'{step:06d}.json'
    files=paths(root/'validation',step)
    if not all(p.is_file() for p in files):
        run_test(['-m','training.nedo_fb','validate',w,dest])
    assert check_states(files)==check
    trace=root/'sphere'/(w.stem+'.csv')
    if not trace.is_file():run_test(['sphere60.py',w])
    rows=list(csv.DictReader(trace.open()))
    last=[v for v in rows if v['outer']=='15' or v['valid']=='False']
    assert len(last)==60 and all(float(r['max_init_error_m'])<1.e-6 for r in rows)
    assert all(math.isfinite(float(r[k])) for r in rows for k in ('force_rms_N','soc_J','net_N') if r['valid']=='True')
    stats=dict(step=step,starts_match=True,complete_50=sum(json.loads(f.read_text())['complete'] for f in files),
               complete_15_sphere=sum(v['valid']=='True' for v in last))
    (root/'checks').mkdir(exist_ok=True)
    (root/'checks'/dest.name).write_text(json.dumps(stats))
    print(stats,flush=True)

arms=["A","B","C"]
targets=[10000,50000,100000,250000,400000,450000,500000]
def run_long(root,step,w):
    os.environ["NEDO_ARM"]=root.name
    out=root/f'rotation_{step}.json'
    status=subprocess.run([sys.executable,"-u","-m","training.nedo_fb","rotate",str(w),str(out),"--assets","../nedo-fb-natural-schur-soc-500k/run/rotation","--frames","600"])
    report=json.loads(out.read_text())
    assert report["step"]==step and report["frames_requested"]==600
    assert status.returncode==0 or not report["complete"]
    print(root,step,"rotation completed",report["complete"],len(report["records"]),flush=True)
while True:
    todo=0
    for step in targets:
        for arm in arms:
            root=Path("jobs")/arm
            w=root/'run'/f'weights_{step:06d}.pt'
            if not w.is_file():
                todo+=1
                continue
            if not (root/'checks'/f'{step:06d}.json').exists():work(root,step,w)
            if not (root/'response'/f'{step:06d}.csv').exists():
                os.environ["NEDO_ARM"]=arm
                run_test(["local_response.py",w])
            if step>=50000 and not (root/f'rotation_{step}.json').exists():run_long(root,step,w)
    if not todo:break
    time.sleep(10)
print('finished validation')
