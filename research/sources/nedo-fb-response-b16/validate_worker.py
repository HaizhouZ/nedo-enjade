"""Process complete, atomically published checkpoints while the trainer runs."""
from pathlib import Path
import time,sys,json,subprocess,csv,os,math,statistics,shutil
root=Path(sys.argv[1])
run=root/'run'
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
for step in (6000,10000,*range(50000,500001,50000)):
    w=run/f'weights_{step:06d}.pt'
    while not w.is_file():
        if (root/'stop_validation').exists():sys.exit(0)
        time.sleep(5)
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
print('validation worker complete',flush=True)
