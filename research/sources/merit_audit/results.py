import numpy as np
a=np.genfromtxt('exact.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
m=a[a['kind']=='merit'];p=a[a['kind']=='pcg'][:len(m)]
assert (p['outer']==m['outer']).all()
def show(u,v):
 def r(x):return round(float(np.median(x)),7)
 print(len(u),'rise',sum(u['rhs']>v['rhs']),'lower',sum(u['merit']<v['merit']))
 for k in 'rhs merit bulk nf nk cap tf tk pretk neg_t normal stuck new K_up top10'.split():
  print(k,r(v[k]),r(u[k]),r(u[k]-v[k]))
 def change(key):return u[key]-v[key]
 for key in ['tk','neg_t','normal','nk','nf','cap','tf']:
  print(key,'flip',sum(change('merit')-change(key)>0),'fraction',r(change(key)/change('merit')))
 print('concentration',*[r(u[key]/u['tk']) for key in ('top10','stuck','new','K_up')])
show(m,p)
for j in [1,2,3,5,10,30]:
 sel=m['outer']==j
 if sel.any():
  print(j,' '.join('%s %.4g'%(key,np.median(m[key][sel]-p[key][sel])) for key in ['merit','bulk','nf','nk','cap','tf','tk']))
print('err',np.quantile(abs(a['err'])/np.maximum(abs(a['merit']),1e-10),[.5,.9,.99,1]),'deg',a['deg'].sum())
print('tangent work integrals',np.median(p['integral32']),np.median(m['integral32']))
for x in ['integral','integral32']:
 z=lambda f:f['merit']-f['neg_t']+f[x]
 print(x,'reverses',sum(z(m)>z(p)),np.median(z(m)-z(p)),'when residual rises',sum((z(m)>z(p))&(m['rhs']>p['rhs'])))
print('median relative discrepancy in quadrature vs merit',np.median(abs(a['integral32']-a['integral'])/abs(a['merit'])))
for start,end in [(1,1),(2,2),(3,30)]:
 ix=(m['outer']>=start)&(m['outer']<=end)
 print('round',start,end,'merit down, rhs up',sum(m['rhs'][ix]>p['rhs'][ix]), 'median fraction tk',np.median(((m['tk']-p['tk'])/(m['merit']-p['merit']))[ix]))
