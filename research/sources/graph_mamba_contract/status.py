from pathlib import Path
from datetime import datetime,timedelta,timezone
import json,statistics,math
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def show():
    run=root/'run'
    train=[json.loads(s) for s in (run/'train.jsonl').read_text().splitlines(keepends=True) if s.endswith('\n')]
    last=read(root/'resume.json')['step']
    speed=[];acc=[];ns=[];dt=[]
    for row in train:
        n=row['step']-last
        ns.append(n)
        dt.append(n/row['steps_per_s'])
        acc.append(n*row['accepted_fraction'])
        last=row['step']
    elapsed=sum(dt)
    rate=sum(ns)/elapsed
    estimate=datetime.now(timezone(timedelta(hours=8)))+timedelta(seconds=(500000-last)/rate)
    live=(Path('/proc')/(root/'train.pid').read_text().strip()/'cmdline')
    print('running',live.exists() and b'code/train.py' in live.read_bytes(),last,'average %.1f updates/s, valid %.4f%%, projected finish %s' % (rate,100*sum(acc)/sum(ns),estimate.strftime('%H:%M UTC+8')))
    recent=train[-25:]
    print('recent sample grad median %.5g peak %.5g, logged abs merit peak %.5g, valid min %.3f' % (statistics.median(x['grad_norm'] for x in recent),max(x['grad_norm'] for x in recent),max(abs(x['merit']) for x in recent),min(x['accepted_fraction'] for x in recent)))
    for p in sorted(run.glob('val_*.json'))[-4:]:
        t=read(p)
        print(p.name,t['complete'],t['warm_committed'],t['median_force_rms_N'],t['warm_median_force_rms_N'])
    for p in (run/'rotation').glob('[0-9]*.json'):
        t=read(p)
        print(p.name,t['frame'] if type(t)==dict else [(r['angle_deg'],r['force_rms_N'],r['slip_m_s'])for r in t])
if __name__=='__main__':show()
