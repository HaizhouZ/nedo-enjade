import json,numpy as np
data=[json.loads(l) for l in open('audit_objective_50000.jsonl')]
def bad(x,metric='q'):
    best,other=sorted((x['40'],x['50']),key=lambda z:z[metric])
    return (best['force']>other['force'],best['soc']>other['soc'],best['force']>other['force'] and best['soc']>other['soc'],best['force']>other['force']*1.1 and best['soc']>other['soc']*1.1)
def pair(a):
    ratio=[v['dKsoc']/v['dKnative'] for x in a for v in (x['40'],x['50']) if v['dKnative']>1e-10]
    print(len(a),np.round(np.quantile(ratio,[.1,.5,.9]),2),*[np.sum([bad(x,m) for x in a],axis=0) for m in ['q','aligned_q']], 'fixed, regressed',sum(bad(x)[2] and not bad(x,'aligned_q')[2] for x in a),sum(not bad(x)[2] and bad(x,'aligned_q')[2] for x in a))
for f in sorted({x['family'] for x in data}):
    print(f,end=' ');pair([x for x in data if x['family']==f])
pair(data)
print('max symmetry defect',max(r['sym_rel'] for r in data),'linear grad',max(r[k]['grad_check'] for r in data for k in ('40','50')))
for x in data:
    if x['50']['fd_K']:
        for i in ('40','50'):
            y=x[i];print(x['outer'],i,'K nat / K soc, FD K / derivative, FD, force, SOC, loss->aligned mJ',*[round(1000*a,5) for a in (y['dKnative'],y['dKsoc'],*y['fd_K'].values(),y['grad_proj'],y['fd_0.02']['q'],y['fd_0.02']['force']/1000,y['fd_0.02']['soc'],y['q'],y['aligned_q'])])
