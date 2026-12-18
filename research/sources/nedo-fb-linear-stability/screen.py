"""Scan unmodified checkpoints on a fixed 600-frame scenario. Repeat every completion."""
import json,sys,subprocess,time,os
from pathlib import Path
def replay(a,k,i):
    root=Path('jobs')/a
    p=root/'screen'/f'{k:06d}-{i}.json'
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        subprocess.run([sys.executable,'-u','-m','training.nedo_fb','rotate',str(root/'run'/f'weights_{k:06d}.pt'),str(p),'--assets','../nedo-fb-natural-schur-soc-500k/run/rotation','--frames','600'],env=dict(os.environ,NEDO_ARM=a),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if not p.exists():
        print(a,k,i,'runtime error');return False
    data=json.loads(p.read_text())
    assert data['step']==k and data['protocol']['arm']==a
    import statistics
    ok=[r for r in data['records'] if r['valid']]
    print(time.strftime('%FT%TZ',time.gmtime()),a,k,i,len(ok),'angle',round(ok[-1]['angle_deg'],2) if data['complete'] else None,'force_p50',round(statistics.median(r['force_rms_N'] for r in ok),5) if ok else None,flush=True)
    return data['complete']
for k in [10000,30000,100000]:
    for a in ['penalty','joint','half','both']:
        w=Path('jobs')/a/'run'/f'weights_{k:06d}.pt'
        while not w.exists():time.sleep(6)
        if replay(a,k,1):replay(a,k,2)
