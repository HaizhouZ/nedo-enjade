"""Run independent response checks and matched trial tests on immutable milestones."""
from pathlib import Path
import json,time,sys,subprocess
base=Path('corrected')
def launch(cmd):
    print(time.strftime('%F %T'),*cmd,flush=True)
    subprocess.run([sys.executable,'-u',*map(str,cmd)],check=True)
def wait_for(p):
    while not p.is_file():
        time.sleep(10)
for k in [6000,10000,20000,50000,100000,150000,200000,250000,300000,350000,400000,450000,490000,500000]:
    tag=f'{k:06d}'
    w=base/'run'/f'weights_{tag}.pt'
    wait_for(w)
    if not (base/'response'/f'{tag}.json').is_file():launch(['probe.py',w])
    if k in (50000,100000,250000,400000,450000,500000):
        wait_for(base/'checks'/f'{tag}.json')
        launch(['scale_watch.py',tag])
        tests=['fixed_ls']
        if k in (250000,400000,450000,500000):tests+=['long_ls','long']
        launch(['matched.py',tag,*tests])
    print('validated',tag,flush=True)
print('finished all panels',flush=True)
