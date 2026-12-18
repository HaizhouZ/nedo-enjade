from pathlib import Path
import json,subprocess,time,sys,os
ref=Path.cwd()
assets=ref.parent/'nedo-fb-natural-schur-soc-500k/run/rotation'
for arm in ['forget','control','reg']:
    cwd=ref if arm!='reg' else ref.parent/'nedo-fb-linear-regularized'
    root=cwd/'jobs'/arm
    k=50000
    w=root/f'run/weights_{k:06d}.pt'
    while not w.exists():time.sleep(15)
    out=root/f'rotation_{k}.json'
    print(time.ctime(),arm,flush=True)
    if not out.exists():
        job=subprocess.run([sys.executable,'-u','-m','training.nedo_fb','rotate',str(w),str(out),'--assets',str(assets),'--frames','600'],cwd=cwd,env=dict(os.environ,NEDO_ARM=arm))
        if not out.exists():
            print(arm,'no report, exit',job.returncode,flush=True)
            continue
    x=json.loads(out.read_text())
    assert x['step']==k and x['protocol']['arm']==arm
    print(arm,'valid frames',sum(r['valid'] for r in x['records']),'full',x['complete'],'angle',x['records'][-1].get('angle_deg') if x['complete'] else None,flush=True)
