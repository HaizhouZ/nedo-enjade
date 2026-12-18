import csv,statistics as s
from pathlib import Path
d=Path(__file__).parent/'rl'
for seed in (0,1):
    assert (d/f'audit{seed}.csv').read_bytes()==(d/f'verify{seed}.csv').read_bytes()
rows=[r for i in (0,1) for r in csv.DictReader(open(d/f'matched{i}.csv'))]
assert len(rows)==864
for fr in ('0','3','7','all'):
    print('frame',fr,'mode meanG medianG medianMM pairedGwins_vs_short medianGratio')
    def get(m,k):
        return [float(r[k]) for r in rows if r['mode']==m and (fr=='all' or r['frame']==fr)]
    b=get('short','G')
    for m in ('one','short','constant','critic','stop','full'):
        a=get(m,'G')
        print(m,'%.6g %.6g %.6g %d %.5f'%(s.mean(a),s.median(a),s.median(get(m,'mm')),sum(x<y for x,y in zip(a,b)),s.median(x/y for x,y in zip(a,b))))
