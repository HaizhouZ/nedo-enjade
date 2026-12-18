import csv,statistics as s,math
from pathlib import Path
root=Path(__file__).parent/'rl'
def read(f):
    return [{k:v if k in ('hist','model') else float(v) for k,v in row.items()} for row in csv.DictReader(open(root/(f+'.csv')))]
allrows=sum([read('bp'+str(i)) for i in range(6)],[])
def pct(a):
    a=sorted(a);return ' '.join('%.4g'%x for x in (a[0],s.median(a),a[math.ceil(.95*len(a))-1],a[-1]))
print('N, maxdiff, bad',len(allrows),max(x['diff'] for x in allrows),sum(not math.isfinite(x['norm']) for x in allrows))
for base in [False,True]:
    data=[x for x in allrows if (x['model']=='base')==base]
    print('base',base,'min median p95 max')
    for h in ['carry','zero']:
        for l in [1,3,5,12]:
            d=[x for x in data if x['L']==l and x['hist']==h]
            print(h,l,len(d),'norm',pct([x['norm'] for x in d]),'ratio',pct([x['ratio'] for x in d]),'cos12',round(s.median(x['cos12'] for x in d),3),'neg',sum(x['cos12']<0 for x in d),'coh',round(s.median(x['coherence'] for x in d),3))
        for k in ['back3','back5','back12']:
            print(h,k,pct([x[k] for x in d]))
    a=[x for x in data if x['L']==3 and x['frame']>0]
    for hz in [None,30,60,120,300]:
        d={m:[x for x in a if x['hist']==m and (not hz or x['hz']==hz)] for m in ['carry','zero','grad','dx']}
        for m in (['zero','grad','dx'] if not hz else ['zero']):
            print('vs carry',hz,m, 'medianRatio/wins',*[k+' %.4g/%d'%(s.median(x[k]/y[k] for x,y in zip(d[m],d['carry'])),sum(x[k]<y[k] for x,y in zip(d[m],d['carry']))) for k in ['G','Q','mm','norm']])
if len(read('closed0'))==576 and len(read('closed1'))==576:
    a=[]
    for i in '01':
        rows=read('closed'+i)
        ref=read('short'+i)
        for m in ['zero','grad','dx']:
            sub=[x for x in rows if x['hist']==m]
            for j in range(0,192,8):
                x,y=sub[j:j+8],ref[j:j+8]
                assert x[0]['G']==y[0]['G'] and x[0]['hz']==y[0]['hz']
                a.append((m,x[0]['hz'],*[sum(z[k] for z in x[1:])/sum(z[k] for z in y[1:]) for k in ['G','Q','mm']],x[-1]['drift']/y[-1]['drift']))
    for hz in [None,30,60,120,300]:
        for m in ['zero','grad','dx']:
            d=[r for r in a if r[0]==m and (not hz or r[1]==hz)]
            print('closed',hz,m,*['%.4g/%d'%(s.median(x[k] for x in d),sum(x[k]<1 for x in d)) for k in [2,3,4,5]])
