import json, numpy as np
v=list(map(json.loads,open('loss_rounds_50000.jsonl')))
for f in sorted(set(x['family'] for x in v)):
 for pol in (40000,50000):
  rows=[x for x in v if x['family']==f and x['policy']==pol]
  if len(rows)!=15:continue
  loss=np.array([x['loss_decrease'] for x in rows]);gr=np.array([x['grad_theta'] for x in rows])
  print(f,pol,'Δ1, median Δ2-15, first share positive, first grad share, first 3 grad share',*['%.4g'%x for x in (loss[0],np.median(loss[1:]),max(0,loss[0])/np.maximum(0,loss).sum(),gr[0]/gr.sum(),gr[:3].sum()/gr.sum())])
  if f=='layered4':
   for x in rows[:6]:
    a,b,c=(x['trials'][k] for k in ('0','40000','50000'))
    print(x['outer'],*[f'{z:.5g}' for z in (x['pre_force'],x['pre_schur'],a['q'],b['q'],c['q'],b['force'],c['force'],b['soc'],c['soc'],x['grad_theta'])])
for pol in [40000,50000]:
 for k in (1,2):
  rows=[x for x in v if x['policy']==pol and (x['outer']==1)==(k==1)]
  def ranks(x):
   a,b=(x['trials'][z] for z in ('40000','50000'))
   best,bad=sorted((a,b),key=lambda z:z['q'])
   return b['q']<a['q'],best['force']>bad['force'],best['soc']>bad['soc'],(best['force']>bad['force'] and best['soc']>bad['soc']),best['force']>1.1*bad['force'] and best['soc']>1.1*bad['soc']
  print(pol,k,len(rows), np.sum([ranks(x) for x in rows],axis=0))
