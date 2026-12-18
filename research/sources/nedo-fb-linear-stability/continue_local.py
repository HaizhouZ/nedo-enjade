"""Use already mirrored optimizer checkpoints after Vast teardown, no new rental."""
import os,time,json,sys,subprocess
from pathlib import Path
cloud=Path('../../cloud/stability')
left=['half','both','native','edit']
while not (cloud/'released').is_file():time.sleep(10)
if (cloud/'final.sha').exists():
    print('all cloud jobs completed and verified on host');sys.exit(0)
while True:
    if (cloud/'final.sha').exists():sys.exit(0)
    pending=[a for a in left if not (Path('jobs')/a/'migrated').exists() and not (Path('jobs')/a/'run/weights_500000.pt').exists()]
    if not pending:break
    count=sum(subprocess.run(['systemctl','--user','is-active','--quiet','nedo-linear-'+a]).returncode==0 for a in left+['delta'])
    # Allow two training processes plus an independent short validation process.
    if count>=2:
        time.sleep(15)
        continue
    def age(a):
        with open('jobs/'+a+'/run/train.jsonl','rb') as f:
            f.seek(max(0,os.fstat(f.fileno()).st_size-30000))
            return max(json.loads(x)['step'] for x in f.readlines()[1:] if x.endswith(b'\n'))
    arm=max(pending,key=age)
    print(time.ctime(),arm,age(arm),flush=True)
    subprocess.run([sys.executable,'resume.py'],env={**os.environ,'NEDO_ARM':arm,'CUDA_VISIBLE_DEVICES':''},check=True)
    time.sleep(10)
print('no pending transfers',flush=True)
