"""Same fixed 600-frame native rotation stress test, independently of training."""
from observe import *
import subprocess
def check(tag,k):
    c=arms[tag]
    dst=c/f'rotation/{k:06d}.json'
    if not dst.exists():
        p=subprocess.run(['bash',str(c.parent/'rotate-check.sh'),tag,str(k)],timeout=600)
        p.check_returncode()
    q=json.loads(dst.read_text())
    assert q['step']==k and q['frames_requested']==600
    x=[r for r in q['records'] if r['valid']]
    print(tag,k,len(x),q['complete'],x[-1]['angle_deg'] if x else None,q['records'][-1].get('geometry_failure'),flush=True)
    return q
if __name__=='__main__':
    finished=set()
    while True:
        for k in schedule:
            for tag in ('raw','absolute'):
                if (tag,k) in finished:continue
                if not sphere(arms[tag],k):continue
                try:
                    check(tag,k)
                    finished.add((tag,k))
                except Exception as exc:
                    print('rotation execution failure',tag,k,exc,flush=True)
        if len(finished)==2*len(schedule):break
        time.sleep(60)
