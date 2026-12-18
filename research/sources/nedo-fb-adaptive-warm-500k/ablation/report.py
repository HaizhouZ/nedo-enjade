from pathlib import Path
import json,csv,sys,statistics as stat,numpy as np
from collections import defaultdict
D=Path(__file__).resolve().parent
def combine(path):
    rows=json.loads(path.read_text())
    groups=defaultdict(list)
    for r in rows:groups[r['arm'],r['step']].append(r)
    out=[]
    with open(path.with_suffix('.csv'),'w') as f:
        w=csv.writer(f);w.writerow('variant step family clip frame committed cold_force_N cold_net_N max_proposal_mm max_scale_mm round8_gain warm_force_N'.split())
        for (arm,j),items in groups.items():
            if len(items)!=9:continue
            cold=[];warm=[];bad=[];obs=None;moving=None;peak=0
            for r in items:
                a=r['cold'];b=r['warm']
                if r['commit']:pass
                else:bad.append(r['family'])
                last=a[-1].get('force')
                if last is not None:cold.append(last)
                if r['family']=='obstacle':obs=last
                if r['family']=='moving_obstacle':moving=last
                wval=b[-1].get('force') if b else None
                if wval is not None:warm.append(wval)
                u=max(t.get('peak_mm',0) for t in a);peak=max(u,peak)
                w.writerow([arm,j,r['family'],r['clip'],r['first'],int(r['commit']),last,a[-1].get('net'),u,max(t.get('scale_mm',0) for t in a),a[7].get('gain') if len(a)>7 else None,wval])
            info=[arm,j,len(cold),len(bad),len(warm),stat.median(cold) if cold else None,max(cold,default=None),obs,moving,stat.median(warm) if warm else None,max(warm,default=None),peak,','.join(bad)]
            out.append(info)
    print('variant step completed failedCommit warm median max obstacle moving warmMed warmMax maxMM badFamily')
    with open(D/(path.stem+'_summary.csv'),'w') as f:
        w=csv.writer(f);w.writerow('variant step completed failedCommit warm median max obstacle moving warmMed warmMax maxMM badFamily'.split())
        for a in out:
            w.writerow(a)
            print(*[round(x,5) if isinstance(x,float) and x<10 else f'{x:.4g}' if isinstance(x,float) else x for x in a])
if __name__=='__main__':
    for s in sys.argv[1:]:combine(D/(s+'.json'))
