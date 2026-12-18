"""Handoff only our job at a fully written checkpoint while blocked on validation."""
import sys,time,os,json,signal,shutil
from pathlib import Path as P
pid=int(P('train.pid').read_text())
step=int(sys.argv[1])
parent=P(f'/proc/{pid}')
assert pid==3331058 and b'code/train.py' in (parent/'cmdline').read_bytes() and parent.joinpath('cwd').resolve()==P.cwd()
assert 'PASS 11' in P('phase2/verify.log').read_text()
assert 'PASS warm' in P('phase2/trans.log').read_text()
assert 'Schur_fd_rel' in P('phase2/natural.log').read_text()
assert 'validation 230111 9' in P('phase2/short.log').read_text()
files=['soc_backend.py','fixed_sampler.py','fb.py','train.py']
for name in files:
    compile(P('phase2/fast',name).read_text(),name,'exec')
target=P(f'run/weights_{step:06}.pt')
assert not target.exists()
while not target.exists():
    assert parent.exists()
    time.sleep(.2)
deadline=time.monotonic()+20
while True:
    kids=(parent/f'task/{pid}/children').read_text().split()
    if any(b'pd_validate.py' in (P('/proc')/kid/'cmdline').read_bytes() for kid in kids):break
    assert time.monotonic()<deadline
    time.sleep(.025)
os.kill(pid,signal.SIGSTOP)
try:
    import torch
    d=torch.load('run/checkpoint.pt',weights_only=True,map_location='cpu')
    assert d['step']==step and set(d['optimizers'])=={'muon','adamw'}
    assert json.loads(P('run/train.jsonl').read_text().splitlines()[-1])['step']==step
    shutil.copyfile('run/checkpoint.pt',f'phase2/resume-{step}.pt')
    val=P(f'run/val_{step:06}.json')
    deadline=time.monotonic()+120
    while not val.exists() or not val.stat().st_size:
        assert time.monotonic()<deadline
        time.sleep(.2)
    time.sleep(.4)
    assert json.loads(val.read_text())['step']==step
    print('validated',step,d['pool']['source'],flush=True)
    for name in files:
        shutil.copy('phase2/fast/'+name,'code/'+name+'.new')
    for name in files:os.replace('code/'+name+'.new','code/'+name)
    os.kill(pid,signal.SIGTERM)
finally:
    os.kill(pid,signal.SIGCONT)
deadline=time.monotonic()+20
while parent.exists() or not P('exit_code').exists():
    assert time.monotonic()<deadline
    time.sleep(.01)
P('exit_code').replace('phase2/previous-exit')
print('resuming',step,flush=True)
