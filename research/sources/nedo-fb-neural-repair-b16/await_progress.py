"""Local read-only event monitor; exit early on a failure or a new evaluation."""
import sys,time,os,json,subprocess
from pathlib import Path
import statistics
t0=time.monotonic()
interval=float(sys.argv[1]) if len(sys.argv)>1 else 180
here=Path(__file__).parent.resolve()
os.chdir(here)
c=Path('../../cloud/neural')
def logtail(path):
    if not path.exists():return []
    with open(path,'rb') as f:
        f.seek(max(0,path.stat().st_size-105000))
        return f.read().decode(errors='ignore').splitlines()
def status(tag):
    p=Path('../nedo-fb-dual-abs-b16/absolute') if tag=='absolute' else Path(tag)
    path=p/'run/train.jsonl'
    if not path.exists():return 'no log',None
    rs=[json.loads(s) for s in logtail(path) if s.startswith('{"step":') and s.endswith('}')][-50:]
    if not rs:return 'empty',None
    x=rs[-1]
    reject=sum(r['geometry_failed'] for r in rs)
    missing=reject-sum(r.get('reject_grad_nonzero',r.get('reject_seed_nonzero',0)) for r in rs)
    s=sum(r['skipped_updates'] for r in rs)
    flags=[]
    if s:flags.append('skipped')
    if missing>max(1,reject*.001):flags.append('missing_gradient')
    if x['grad_norm']==None or x['parameter_norm']==None:flags.append('nonfinite')
    if x['step']<500000:
        if time.time()-path.stat().st_mtime>270:flags.append('stale')
        if tag=='absolute' and (c/'repair-stopped').exists():flags.append('cloud stopped')
        if tag=='raw' and not Path('/proc/'+(p/'pid').read_text().strip()).exists():flags.append('local stopped')
    if not flags:
        for line in logtail(p/'log')[-12:]:
            if 'out of memory' in line or 'Traceback (' in line or 'illegal memory' in line or 'exit ' in line and not line.endswith(' 0'):
                flags.append('error');break
    info=(x['step'],x['source'],round(100*statistics.mean(r['geometry_failure_fraction'] for r in rs),2),missing,round(x['readout_norm'],3),s)
    return flags,info
def events():return [(p.name,p.stat().st_size) for d in ('../nedo-fb-dual-abs-b16/absolute','raw') for p in sorted(Path(d+'/rotation').glob('*.json'))]+[p.name for p in sorted(Path('scores').glob('*.json'))]
before=events()
while True:
    rows=[status(x) for x in ('raw','absolute')]
    if any(r[0] for r in rows) or events()!=before or time.monotonic()-t0>=interval:break
    time.sleep(min(12,max(.1,interval-(time.monotonic()-t0))))
print(time.strftime('%H:%M:%S',time.gmtime()),'raw,absolute: step/source/last5k reject%/missing/readout/skip',rows)
if events()!=before:print('events',[z for z in events() if z not in before])
