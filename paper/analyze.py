"""Recreate the figures and check the paired measurements from exported scalars."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

base = Path(__file__).resolve().parent
mpl.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.left':False, 'axes.spines.bottom':False,
                     'axes.axisbelow':True, 'axes.labelcolor':'#263c50',
                     'axes.titlesize':9, 'axes.titleweight':'bold',
                     'xtick.major.size':0, 'ytick.major.size':0,
                     'legend.frameon':False, 'pdf.fonttype':42})
ink,teal,red,blue = '#243952','#007969','#b54024','#435ab1'
frames = list(range(605,1200,10))
tags = ['05','08']


def read(name):
    with (base/name).open() as fp:
        return list(csv.DictReader(fp))


def save(fig, name):
    fig.savefig(base/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.025,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def grid(ax):
    ax.grid(axis='y',color='#d8dfe4',lw=.55)


def grouped(data, keys):
    out = {tuple(row[k] for k in keys):row for row in data}
    assert len(out)==len(data)
    return out


def local():
    raw = read('data/response.csv')
    r = grouped(raw, ['id','frame','step','factor'])
    assert len(r)==2880
    fig, axes = plt.subplots(1,2,figsize=(6.45,1.98),sharey=True)
    sensitivity = {c: [] for c in (1.005,1.01,1.02)}
    for ax,v in zip(axes,tags):
        grid(ax)
        for i,step in enumerate([2,5,15]):
            def values(c):
                rows = [r[v,str(f),str(step),str(c)] for f in frames]
                a = np.array([[float(t[k]) for k in ['log_norm','direction','scale','cosine','replay_err']] for t in rows])
                np.testing.assert_allclose(a[:,0],a[:,1]+a[:,2],atol=1e-12)
                return a
            for c, parts in sensitivity.items():
                parts.append((values(c)-values(1/c))[:,:3]/(2*np.log(c)))
            elastic = sensitivity[1.01][-1]
            assert np.isfinite(elastic).all()
            print(v, step, 'local',np.round(np.median(elastic,axis=0),4),
                  'negative',sum(elastic[:,0]<0),'direction larger',sum(abs(elastic[:,1])>abs(elastic[:,2])))
            for c in [.5,2.]:
                z = values(c)
                print(c, 'ratio, cosine, replay', np.round([np.median(np.exp(z[:,0])),*np.median(z[:,3:],axis=0)],4),
                      'direction larger',sum(abs(z[:,1])>abs(z[:,2])))
            for j,(label,color,mark) in enumerate([('Total',ink,'o'),('Direction output',teal,'s'),('Scale output',red,'D')]):
                low,m,hi = np.percentile(elastic[:,j],[10,50,90])
                x = i+(j-1)*.2
                ax.vlines(x,low,hi,color=color,lw=1.6)
                ax.plot(x,m,mark,ms=4.8,color=color,label=label if not i else None)
        ax.set_xticks([0,1,2],['2','5','15'])
        ax.set_xlabel('Update index')
        ax.set_title(f'({chr(97+tags.index(v))})   Checkpoint {v}',loc='left')
        ax.set_xlim(-.5,2.5)
        ax.axhline(0,color='#8493a1',lw=.7)
    axes[0].set_ylabel('Step-norm elasticity')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,
               bbox_to_anchor=(.5,1.23),columnspacing=1.7,handletextpad=.25)
    for c, parts in sensitivity.items():
        e=np.concatenate(parts)
        print('radius', c, 'negative',sum(e[:,0]<0),'D larger',sum(abs(e[:,1])>abs(e[:,2])),
              'max abs group median change', np.max(np.abs(np.median(parts,axis=1)[:,0]-np.median(sensitivity[1.01],axis=1)[:,0])))
    save(fig,'response')


def closed():
    r = grouped(read('data/replay.csv'),['id','arm','frame','updates'])
    assert len(r)==11520
    hist = read('data/end15.csv')
    fig,axes = plt.subplots(1,2,figsize=(6.45,2.04))
    styles = [('direction','Direction only',teal,'--'),('scale','Scale only',blue,':'),
              ('mild','Both, half log change',ink,'-.'),('within','Both, full change',red,'-')]
    for v,ax in zip(tags,axes):
        def grad(m):
            a = np.array([[float(r[v,m,str(f),str(j)]['grad_norm']) for j in range(16)] for f in frames])
            assert np.isfinite(a).all() and (a>0).all()
            return a
        g = grad('replay')
        for rec in hist:
            if rec['ver'] != v:
                continue
            a = grad(rec['mode'])
            d = a[:,-1]/g[:,-1]
            np.testing.assert_allclose([np.median(a[:,-1]),np.median(d),sum(d>1)],
                [float(rec[k]) for k in ('g15_med','g15_paired_median_factor','n_worse')],rtol=1e-6)
        ratio = grad('within')/g
        inter = ratio*g*g/(grad('direction')*grad('scale'))
        t=ratio[:,-1]
        print(v,'paired',np.quantile(t,[.1,.5,.9]),'above 10',sum(t>10),
              'block medians',np.round(np.median(t.reshape(6,10),axis=1),2))
        print('interaction',np.quantile(inter[:,-1],[.1,.5,.9]),sum(inter[:,-1]>1))
        grid(ax)
        ax.axhline(1,color='#8493a1',lw=.7)
        for m,label,color,style in styles:
            y=np.median(grad(m)/g,0)
            ax.plot(range(1,16),y[1:],ls=style,color=color,lw=1.75,label=label)
        ax.set(title=f'({chr(97+tags.index(v))})   Checkpoint {v}',xlabel='Completed updates')
        ax.set_xlim(1,15)
        ax.set_xticks([1,3,5,7,9,11,13,15])
        ax.set_ylim(.8, max(2.3,np.max(np.median(ratio,0))*1.08))
    axes[0].set_ylabel('Median paired ratio')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=4,
               bbox_to_anchor=(.5,1.21),columnspacing=1.,handletextpad=.4)
    save(fig,'replay')


def tails():
    root = 'data'
    fig,axes = plt.subplots(1,2,figsize=(6.45,2.02),sharey=True)
    for ax,d in zip(axes,'FC'):
        grid(ax)
        for c,color,m in [('F',red,'o'),('C',teal,'s')]:
            rows = [r for r in read(f'{root}/head_{d}{c}.csv') if r['j']=='15']
            assert sorted(int(r['frame']) for r in rows)==frames
            y=np.sort([float(r['R']) for r in rows])
            print(d+c,np.quantile(y,[.5,.9]),sum(y>100))
            ax.plot(np.arange(1,61),y,color=color,lw=1.5,marker=m,ms=2.8,markevery=4,
                    label=f'{c} control')
        ax.axhline(100,lw=.75,ls='--',color=ink)
        ax.set_yscale('log')
        ax.set_yticks([10,30,100,300,1000])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off()
        ax.set_xticks([1,15,30,45,60])
        ax.set_xlim(1,60)
        ax.set_xlabel('Rank among 60 starts')
        ax.set_title(f'({chr(97+"FC".index(d))})   {d} direction',loc='left')
    axes[0].set_ylabel('Trial residual (mN)')
    axes[0].legend(loc='upper left',borderaxespad=.1,handlelength=1.8)
    save(fig,'tail')


if __name__=='__main__':
    (base/'figures').mkdir(exist_ok=True)
    local()
    closed()
    tails()
