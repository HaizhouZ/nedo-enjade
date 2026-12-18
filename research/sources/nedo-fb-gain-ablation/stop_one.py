"""Stop just the requested ablation and its launcher, preserving all checkpoints."""
import os,sys,signal,time
from pathlib import Path
root=Path(__file__).resolve().parent
key=sys.argv[1]
assert key in {'base','global','both','temporal'}
p=int((root/key/'worker.pid').read_text())
def verify(i):
    assert Path(f'/proc/{i}/cwd').resolve()==root
    return [x.decode() for x in Path(f'/proc/{i}/cmdline').read_bytes().strip(b'\0').split(b'\0')]
v=verify(p)
assert v[0] in ('bash','/bin/bash') and v[1:]==['worker.sh',key],v
pid=int(Path(f'/proc/{p}/task/{p}/children').read_text().split()[0])
cmd=verify(pid)
assert 'training.nedo_fb' in cmd and 'train' in cmd and str(root/key/'run') in cmd,cmd
assert os.getpgid(p)==os.getpgid(pid)
grp=os.getpgid(p)
assert grp==p,(grp,p)
print('stop',key,p,pid,flush=True)
os.killpg(grp,signal.SIGTERM)
for _ in range(60):
    if not Path(f'/proc/{pid}').exists(): break
    time.sleep(.1)
print('alive',Path(f'/proc/{pid}').exists())
