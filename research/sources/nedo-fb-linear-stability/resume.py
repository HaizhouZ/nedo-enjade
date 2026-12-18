"""Verified cold continuation of only a released cloud job, if the cap was hit."""
import os,json,subprocess,sys,hashlib
from pathlib import Path as P
import torch
from training.nedo_fb.protocol import read
arm=os.environ['NEDO_ARM']
assert arm in ['half','both','native','edit']
assert P('../../cloud/stability/released').exists()
root=P('jobs')/arm
p=root/'run'
if (root/'done').exists() or (p/'weights_500000.pt').is_file():
    print(arm,'already complete')
    sys.exit(0)
ck=p/'checkpoint.pt'
state=read(ck)
k=state['step']
assert 0<=k<500000 and k%1000==0 and state['init_seed']==317
assert all(torch.isfinite(t).all() for t in state['network'].values())
status=subprocess.run(['systemctl','--user','is-active','--quiet','nedo-linear-'+arm])
assert status.returncode!=0
archive=root/f'at_migration_{k}'
archive.mkdir()
(archive/'checkpoint.pt').hardlink_to(ck)
f=p/'train.jsonl'
lines=f.read_text().splitlines(keepends=True)
kept=[l for l in lines if l.endswith('\n') and json.loads(l)['step']<=k]
assert not k or json.loads(kept[-1])['step']==k
(archive/f.name).write_text(''.join(lines))
f.with_suffix('.tmp').write_text(''.join(kept))
f.with_suffix('.tmp').replace(f)
(root/'migrated').write_text(json.dumps({'step':k,'cloud_checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'cold_restart':True}))
subprocess.run(['systemd-run','--user','--unit=nedo-linear-'+arm,'--property=WorkingDirectory='+os.getcwd(),str(P('local.sh').resolve()),arm],check=True)
