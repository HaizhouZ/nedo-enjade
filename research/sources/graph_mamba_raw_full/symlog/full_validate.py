"""Serial GPU callbacks, independent of the training process."""
import subprocess,sys,json,time,os,fcntl
from pathlib import Path
d=Path('symlog/full')
lock=(d/'validation.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
marks=json.loads((d/'protocol.json').read_text())['eval_steps']
sphere=set(marks)
val={10000,100000,300000,500000}
spin={500000}
for t in marks:
    if t not in sphere|val|spin: continue
    while not (d/f'ready_{t:06d}').exists():
        if (d/'exit').exists():sys.exit(2)
        time.sleep(3)
    tasks=[]
    if t in sphere:
        tasks.append(('sphere',['symlog/full_sphere.py',f'live/{t}',*([f'ema/{t}'] if t==500000 else [])],[d/a/f'sphere_{t:06d}.json' for a in (['live','ema'] if t==500000 else ['live'])]))
    for a in ('live','ema'):
        if t in val:tasks.append((f'val_{a}',['symlog/full_val.py',str(t),a],[d/a/f'val_{t:06d}.json']))
        if t in spin:tasks.append((f'spin_{a}',['symlog/full_spin.py','log','317',str(t),a],[d/a/'rotation'/f'{t}.json']))
    for kind,args,dests in tasks:
        def finished():
            return all(x.exists() or (kind.startswith('spin') and x.with_name(f'{t}_failure.json').exists()) for x in dests)
        if finished():continue
        for i in range(2):
            print('start',t,kind,i,time.ctime(),flush=True)
            try:
                res=subprocess.run([sys.executable,'-u',*args],timeout=600)
            except subprocess.TimeoutExpired:
                print('timeout',t,kind,flush=True)
            if finished():break
            time.sleep(3)
        if not finished():
            (d/f'failed_{t}_{kind}').touch()
        print('end',t,kind,finished(),time.ctime(),flush=True)
(d/'validation_done').touch()
