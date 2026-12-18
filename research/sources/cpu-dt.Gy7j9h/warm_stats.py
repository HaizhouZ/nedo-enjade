import statistics as s,collections,csv,math
from pathlib import Path
root=Path(__file__).parent
folder=root/'warm_ab'
D=collections.defaultdict(dict)
for path in sorted(folder.glob('*.csv')):
 for row in csv.DictReader(open(path)):
    if int(row['hz'])!=30:continue
    i=tuple(int(row[k]) for k in ['seed','i','hz','frame','k'])
    D[row['mode']+row['hist']][i]=tuple(float(row[k]) for k in ['mm','Q','force'])
ks=[0,1,5,12,20,30,50,75,100,150,200]
methods=['onecarry','shortcarry','onereset','shortreset']
ref={}
for path in sorted((root/'plateau').glob('mlp*.csv')):
 for r in csv.DictReader(open(path)):
    if r['name']=='short' and int(r['k']) in ks:
        ix=tuple(int(r[k]) for k in ('seed','case','hz','frame','k'))
        ref[ix]=float(r['mm'])
assert len(ref)==528
for n,d in D.items():
 for key,value in d.items():
    if key[-2]==4:continue
    if key[-1]==0 or n=='shortcarry': assert abs(ref[key]-value[0])<1.e-10,(key,value,ref[key])
    assert all(math.isfinite(v) for v in value)
def cases(which,hz=0,sd=None):
 return [k[:-1] for k in D['onecarry'] if k[-1]==200 and (k[3]==4)==which and (not hz or k[2]==hz) and (sd is None or k[0]==sd)]
def seq(n,ix,k,c=0):return [D[n][x+(k,)][c] for x in ix]
def ratio(a,b):return [x/y for x,y in zip(a,b)]
def result(own,hz=0,sd=None):
 ix=cases(own,hz,sd)
 print('own',own,'hz',hz,'seed',sd,'n',len(ix),'mm12/50/100/200, Q200, paired mm200/50, Q200/50, plateau count')
 for n in methods:
    if not all(x+(200,) in D[n] for x in ix):continue
    ratios=[ratio(seq(n,ix,200,c),seq(n,ix,50,c)) for c in (0,1)]
    print(n,*['%.6g'%s.median(a) for a in [*[seq(n,ix,k) for k in (12,50,100,200)],seq(n,ix,200,1),*ratios]],*[sum(r>=.9 for r in a) for a in ratios])
 for a,b in [('shortcarry','onecarry'),('shortreset','onereset'),('shortreset','shortcarry'),('onereset','onecarry')]:
    if not all(x+(200,) in D[n] for x in ix for n in (a,b)):continue
    print(a,b,'mm + Q paired ratio/wins at 200',*[('%.4f/%d'%(s.median(r),sum(x<1 for x in r))) for r in [ratio(seq(a,ix,200,c),seq(b,ix,200,c)) for c in (0,1)]])
result(False);result(True)
for hz in (30,):result(False,hz)
for sd in (0,1):result(False,sd=sd)
if all(len(D[n])==396 for n in methods):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(11,4.6))
 for ax,own,title in zip(axs,[False,True],['Matched problems, cold solver history','Frame 4 of each model’s own rollout']):
    ix=cases(own)
    for n,color,label,ls in zip(methods,['#b56b25','#2155a3','#b56b25','#2155a3'],['1 step, carry','3 steps, carry','1 step, reset','3 steps, reset'],['-','-','--','--']):
        ax.plot(ks,[s.median(seq(n,ix,k)) for k in ks],ls=ls,label=label,color=color,lw=2)
    ax.set_title(title,loc='left',fontsize=12);ax.set_yscale('log');ax.set_ylabel('Median position error (mm)');ax.set_xlabel('Solver iteration');ax.grid(alpha=.2);ax.spines[['right','top']].set_visible(False)
 fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4)
 fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(folder/'curves.png',dpi=145)
