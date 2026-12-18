from pathlib import Path
import sys,time,os,subprocess
while True:
    missing=0
    for step in [10000,50000,100000,250000,400000,450000,500000]:
        for arm in ['half','both']:
            p=Path('jobs')/arm
            if (p/'response'/f'{step:06d}.csv').exists():continue
            w=p/'run'/f'weights_{step:06d}.pt'
            if not w.exists():
                missing+=1
                continue
            subprocess.run([sys.executable,'-u','local_response.py',str(w)],env=dict(os.environ,NEDO_ARM=arm),check=True)
    if missing==0:break
    time.sleep(24)
