import numpy as np
def load(p):
 return np.atleast_1d(np.genfromtxt(p+'.csv',delimiter=',',names=True,dtype=None,encoding='utf8'))
def med(a):return '%.5g'%np.median(a)
f=load('fixed')
first=f[f['inner']==0]
last=np.array([f[f['frame']==k][-1] for k in first['frame']])
print('fixed',len(first),'M lower and RHS rises',sum((last['live_merit']<first['live_merit'])&(last['rhs']>first['rhs'])), 'RHS',med(first['rhs']),med(last['rhs']),'steps',last['inner'],'grad',med(first['fixed_grad']),med(last['fixed_grad']),'M',med(first['fixed_merit']),med(last['fixed_merit']),'live M',med(first['live_merit']),med(last['live_merit']))
print('fixed relative improvement',med((last['fixed_merit']/first['fixed_merit']-1)*100), 'native change %',med((last['rhs']/first['rhs']-1)*100))
print('M lower & RHS rises, fixed',sum((last['fixed_merit']<first['fixed_merit'])&(last['rhs']>first['rhs'])))
a=load('live');q=a[a['kind']=='quad'];m=a[a['kind']=='merit']
s=load('scaled');u=s[s['kind']=='merit'];t=load('scaled_start');t=t[t['kind']=='merit']
print(len(u),len(t))
assert np.array_equal(q['frame'],u['frame']) and np.array_equal(q['outer'],u['outer'])
assert np.array_equal(q['pre'][::30],u['pre'][::30])
assert np.array_equal(u['frame'],t['frame']) and np.array_equal(u['outer'],t['outer'])
for d in [q,m,u]:
 print('final trials',*[med(d['rhs'][j-1::30]) for j in [1,2,3,5,10,15,20,30]])
 print('time/frame ms',med(d['ms'].reshape(-1,30).sum(1)),'probes',med(d['calls']),'accepted',med(d['accepted']),'backtrack stops',sum(d['stop']==1),'merit decreases from 0',sum(d['merit']<0),'binding',max(d['trial_error']),'force diff',max(d['mismatch']),'diag',max(d['diag']),max(d['status']))
 print('below .001',sum(d['rhs'].reshape(-1,30).min(1)<.001),'better than Q by round 30',sum(d['rhs'][29::30]<q['rhs'][29::30]))
for mask in [u['outer']==1,u['outer']>0,u['accepted']>1]:
 z=u[mask];b=t[mask]
 print('pairs',len(z),'M lower',sum(z['merit']<b['merit']),'M lower and RHS up',sum((z['merit']<b['merit'])&(z['rhs']>b['rhs'])),'RHS',med(b['rhs']),med(z['rhs']),'M improve %',med(100*(z['merit']/b['merit']-1)),'RHS change %',med(100*(z['rhs']/b['rhs']-1)))
