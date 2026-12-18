from pathlib import Path
import statistics as S, csv, math
folder=Path(__file__).parent/'temporal'
models=['mlp','gru','min','mamba']
def read(m,ext):
    rows=[]
    for seed in '01':
        p=folder/(m+seed+'.'+ext)
        if not p.exists():return []
        for r in csv.DictReader(open(p)):
            rows.append(dict(seed=seed,**{k:float(v) for k,v in r.items()}))
    return rows
def med(x):return round(S.median(x),6)
for m in models:
    a=read(m,'train');norm=sorted(x['norm'] for x in a)
    assert len(a)==160 and all(math.isfinite(x) for x in norm)
    print('preclip',m,med(norm),round(norm[151],4),round(norm[-1],4),sum(x>1 for x in norm))
for hz in (None,(30,60),(30,),(60,),(120,300)):
    print('hz',hz,'meanG medianG mm drift8 Gwin mmwin pairedG/MLP mm/MLP')
    for m in models:
        a=read(m,'csv')
        if len(a)!=384:continue
        aa=[]
        for j in range(0,len(a),8):
            x=a[j:j+8]
            if hz and x[0]['hz'] not in hz:continue
            aa.append([S.mean(y['G'] for y in x),S.mean(y['mm'] for y in x),x[-1]['drift']])
        if m=='mlp':base=aa
        print(m,round(S.mean(x[0] for x in aa),7),*[med(col) for col in zip(*aa)],*[sum(x[k]<y[k] for x,y in zip(aa,base)) for k in [0,1]],*[med(x[k]/y[k] for x,y in zip(aa,base)) for k in [0,1]])
print('stiff: median load projection at iterations 1,3,5,10,12,20,30,50 | response error(mm) at 12/50 | solve error at 12/50')
for m in models:
    a=read(m,'stiff')
    if len(a)!=(192 if m=='mlp' else 384):continue
    for flag in ([0] if m=='mlp' else [0,1]):
        b=[r for r in a if r['clear']==flag]
        print(m,flag,*[med(x['drive_gain'] for x in b if x['k']==k) for k in (1,3,5,10,12,20,30,50)],*[med(x[col] for x in b if x['k']==k) for col in ('resp_err_mm','err_mm') for k in (12,50)])
        if flag==0:orig=b
        else:
            for k in (12,50):
                pairs=[(x,y) for x,y in zip(orig,b) if x['k']==k]
                print('memory wins vs reset',k,sum(x['resp_err_mm']<y['resp_err_mm'] for x,y in pairs),med(x['resp_err_mm']/y['resp_err_mm'] for x,y in pairs))
def metrics(a):
    return [[S.mean(y['G'] for y in a[j:j+8]),S.mean(y['mm'] for y in a[j:j+8]),a[j+7]['drift']] for j in range(0,len(a),8)]
print('paired ratios + wins, numerator vs denominator, G mm drift')
for m,den,ext in [('mamba','mlp','csv'),('gru','gru','forget'),('min','min','forget'),('mamba','mamba','forget'),('mamba','mamba','nossm')]:
    a,b=read(m,'csv'),read(den,ext)
    if len(b)!=384:continue
    assert all((x['seed'],x['hz'],x['i'],x['frame'])==(y['seed'],y['hz'],y['i'],y['frame']) for x,y in zip(a,b))
    for sub in ['all','0','1',30,60,120,300]:
        def filt(rows):return metrics([x for x in rows if sub=='all' or x['seed']==sub or x['hz']==sub])
        v=list(zip(filt(a),filt(b)))
        print(m,den,ext,sub,len(v),*['%.5f/%d'%(S.median(x[k]/y[k] for x,y in v),sum(x[k]<y[k] for x,y in v)) for k in range(3)])
old=[]
for seed in '01':
    rows=list(csv.DictReader(open(folder.parent/'rl'/('closed'+seed+'.csv'))))
    old.extend([{k:float(x[k]) for k in x if k!='hist'} for x in rows if x['hist']=='zero'])
assert len(old)==384
print('prior short BPTT MLP with trained block, zero history at evaluation only: mean G, median mm and drift',S.mean(y['G'] for y in old),med(x[1] for x in metrics(old)),med(x[2] for x in metrics(old)))
