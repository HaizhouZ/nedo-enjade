import csv,glob,statistics as s
from pathlib import Path
r=Path(__file__).parent/'rl'
def read(name):
    return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(open(r/(name+'.csv')))]
methods=['one','short','constant','critic','stop','full']
for group in [None,30,60,120,300]:
    print('hz',group,'method, mean G, median G, median Q, median mm, median drift8, median first G')
    stats={}
    for mode in methods+['base','jac']:
        if not (r/(mode+'0.csv')).exists():continue
        data=[]
        for seed in range(2):
            rows=read(mode+str(seed if mode in methods else 0))
            assert len(rows)==192
            for i in (4,17,20,21,26,45):
                for hz in ([group] if group else [30,60,120,300]):
                    a=[x for x in rows if x['hz']==hz and x['i']==i]
                    data.append([s.mean(x[k] for x in a) for k in ['G','Q','mm']]+[a[-1]['drift'],a[0]['G']])
        stats[mode]=data
        print(mode,*['%.5g'%v for v in [s.mean(x[0] for x in data)]+list(map(s.median,zip(*data)))])
    for mode in ('short','constant','full'):
        a,b=stats['critic'],stats[mode]
        print('critic beats',mode,*[sum(x[j]<y[j] for x,y in zip(a,b)) for j in (0,2,3,4)],'median G ratio',round(s.median(x[0]/y[0] for x,y in zip(a,b)),4))
if (r/'audit1.csv').exists():
    data=read('audit0')+read('audit1')
    for k in ['short','constant','critic','tail_const','tail_critic','stopfactor']:
        print(k,len(data),round(s.median(x[k] for x in data),5),sum(x[k]>x['short'] for x in data))
