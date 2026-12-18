from pathlib import Path
import csv,numpy as np
def fetch(name):return list(csv.DictReader(open(name)))
def col(rows,k):return np.array([float(r[k]) for r in rows])
def med(rows,k):return np.median(col(rows,k))
for arm in ['generic','physics']:
 for name in ['ray','training']:
    path=Path(f'diagnosis/{arm}_{name}.csv')
    if not path.exists():continue
    data=fetch(path)
    print(arm,name,len(data))
    if name=='ray':
        for kind in ['after1','zero2','all']:
            for t in (1,2,5,15):
                a=[x for x in data if x['kind']==kind and int(x['outer'])==t and float(x['ok'])]
                if not a:continue
                print(kind,t,len(a),'non-descent',sum(col(a,'descent')==0), 'force lower',sum(col(a,'force')<col(a,'before')), 'pre / post / net / SOC / rhs / alpha / step_m', *[float(f'{med(a,k):.5g}') for k in ['before','force','net','soc','postg','alpha','moved']])
    else:
        for k in ('6000','50000','400000'):
            a=[x for x in data if x['step']==k]
            v=[r for r in a if float(r['valid'])]
            b=[r for r in a if float(r['geometry'])]
            if not a:continue
            print('  step',k, 'scenes',len(set(r['source'] for r in a)), 'n',len(v),len(b),'rejectGrad',max(col(b,'gradnorm'),default=0),'reject positive',sum(col(b,'qrad')>0),'initial_10_success',sum(r['outer']=='10' for r in v))
            for st in [v,[x for x in v if x['outer']=='1'],[x for x in v if x['outer']!='1']]:
                if not st:continue
                tot=[]
                for src,t in sorted(set((r['source'],r['outer']) for r in st)):
                    rows=[r for r in st if r['source']==src and r['outer']==t]
                    tot.append([sum(col(rows,'raw_proj')),sum(col(rows,'unit_proj'))])
                x,y=np.array(tot).T
                print('    n',len(st),'pos',sum(col(st,'raw_proj')>0),'raw sum %g norm sum %g'%(sum(x),sum(y)),'raw positive groups',sum(x>0),'->',sum(y>0),'of',len(x),'changed +/-',sum((x>0)&(y<0)),'-/+',sum((x<0)&(y>0)),'projection disagreements',sum(col(st,'raw_proj')*col(st,'rad')<0))
