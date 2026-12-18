import statistics as s,csv
from pathlib import Path
folder=Path(__file__).parent/'history_x'
D={}
for path in folder.glob('*.csv'):
 for r in csv.DictReader(open(path)):
    key=tuple(r[k] for k in ['dist','mode','train','prefix','seed','case','obs'])+(int(r['k']),)
    assert key not in D
    D[key]=float(r['mm']),float(r['Q']),float(r['force'])
print('n',len(D))
for dist in ['warm30','warm_ab']:
 for pre in ['matched','flipped']:
    print(dist,pre,'train mode n | carry mm200,reset mm200 | plateau carry/reset | median reset/carry at k=1/12/50/200, energy200 | reset wins mm200')
    for tr in ('carry','reset'):
        for m in ('one','short'):
            prefix=tr if pre=='matched' else ('carry' if tr=='reset' else 'reset')
            keys=[x[:6] for x in D if x[:4]==(dist,m,tr,prefix) and x[-2:]==('reset',200)]
            if not keys:continue
            def vals(obs,k,j=0):return [D[x+(obs,k)][j] for x in keys]
            assert vals('carry',0)==vals('reset',0)
            def ratio(k,j=0):return [x/y for x,y in zip(vals('reset',k,j),vals('carry',k,j))]
            print(tr,m,len(keys),*[round(s.median(vals(o,200)),4) for o in ('carry','reset')],*[sum(a>=.9*b for a,b in zip(vals(o,200),vals(o,50))) for o in ('carry','reset')],*[round(s.median(a),4) for a in [*[ratio(k) for k in (1,12,50,200)],ratio(200,1)]],sum(x<1 for x in ratio(200)))
