import csv,statistics as s,math,collections
from pathlib import Path
folder=Path(__file__).parent/'plateau'
D=collections.defaultdict(dict);seen={}
for p in [*folder.glob('*.csv'),*Path('m3').glob('mthree*.csv')]:
 for r in csv.DictReader(p.open()):
    n=r['name'];key=tuple(int(r[k]) for k in ['seed','case','hz','frame']);k=int(r['k'])
    a={m:float(r[m]) for m in ['mm','Q','force','step']}
    if k==0:
        assert seen.setdefault(key[1:],a)==a
    assert (key,k) not in D[n]
    D[n][key,k]=a
names=['mlp','mthree','mamba','short','base','pcg']
ks=[0,1,3,5,10,12,20,30,40,50,60,75,100,125,150,175,200]
def keys(n,hz=None,t=None):
    return sorted(i for i,k in D[n] if k==0 and (hz==None or i[2]==hz) and (t==None or i[3]==t))
def med(n,k,m='mm',hz=None,t=None):
    return s.median(D[n][i,k][m] for i in keys(n,hz,t))
def report(hz=None,t=None):
 print('hz frame',hz,t,'median mm 12 30 50 100 200 | paired 200/50 mm Q force | mm no 10% drop, Q no 10% drop | 50+50 PCG mm')
 for n in names:
    ix=keys(n,hz,t)
    if not ix:continue
    def ratio(m):return [D[n][i,200][m]/D[n][i,50][m] for i in ix]
    print(n,len(ix),*['%.6g'%med(n,k,'mm',hz,t) for k in [12,30,50,100,200]],*['%.5g'%s.median(ratio(m)) for m in ['mm','Q','force']],*[sum(x>=.9 for x in ratio(m)) for m in ['mm','Q']],('%.6g'%s.median(D[n+'+pcg'][i,100]['mm'] for i in ix)) if n!='pcg' else '')
report()
for hz in (30,60):report(hz)
for t in (0,3):report(t=t)
for n in names:
 if not keys(n):continue
 print(n,'Q50,Q200,force50,force200,step50,step200',*['%.5g'%med(n,k,m) for m in ['Q','force','step'] for k in [50,200]])
for n in ['mthree','mamba','short','mlp']:
 if not keys(n):continue
 for key in ['mm','Q','force']:
    print(n,key,'200/100',s.median(D[n][i,200][key]/D[n][i,100][key] for i in keys(n)))
if __name__=='__main__' and all(len(keys(n))==(24 if n in ('base','pcg') else 48) for n in names):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axs=plt.subplots(1,2,figsize=(11,4.9))
 for ax,m,title in zip(axs,['mm','Q'],['Position RMS error (mm)','Quadratic energy gap']):
    for n,c,lab in [('mlp','#657183','MLP (reset)'),('mthree','#c93628','Mamba-3'),('mamba','#b57916','Mamba-1'),('short','#1568bf','MLP (warm)'),('pcg','#118062','PCG')]:
        ax.plot(ks,[med(n,k,m) for k in ks],label=lab,color=c,lw=2.3 if n in ('short','mamba','pcg') else 1.4)
    ax.set_yscale('log');ax.set_ylim((5e-5,3) if m=='mm' else (1.e-12,.05));ax.set_title(title,loc='left');ax.axvline(50,ls=':',c='#919191');ax.set_xlabel('Solver iteration');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
 fig.legend(*axs[0].get_legend_handles_labels(),ncol=6,loc='lower center',frameon=False)
 fig.suptitle('Fixed implicit step   /   Median across 24 problems at 30 and 60 Hz',x=.065,ha='left',fontsize=14)
 fig.tight_layout(rect=[0,.075,1,.97]);fig.savefig(Path('m3/plateau.png'),dpi=150)
for seed in (0,1):
 a=[i for i in keys('mthree') if i[0]==seed]
 if a:
    print('seed',seed,len(a),s.median(D['mthree'][i,200]['mm'] for i in a),sum(D['mthree'][i,200]['mm']>=.9*D['mthree'][i,50]['mm'] for i in a))
for n in ['mthree','mamba','mlp']:
 a=[float(r['norm']) for sd in range(2) for r in csv.DictReader(open(f'temporal/{n}{sd}.train'))]
 print(n,'clip',sum(v>1 for v in a),len(a),'max',max(a))
