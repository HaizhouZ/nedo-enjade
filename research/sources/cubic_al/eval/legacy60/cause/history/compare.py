from paired_gradient import *
q=pd.concat([pd.read_csv(d/f'train_replay_{l}.csv') for l in 'FC'])
i=['step','source','batch','key','j','model']
p=q[q.step>=200000].pivot(index=i,columns='law',values='back_z')
p['free']=p.F-p.C
p=p.join(x.rename(columns={'trajectory':'model'}).set_index(i)[['own_z','diff']]).reset_index()
assert p['diff'].notna().all()
p['error']=(np.where(p.model=='F',p.F,p.C)-p.own_z)
p['rest']=p.free-p['diff']
print(p.error.abs().quantile([.5,.9,.99,1]))
print(p.groupby(['j','model'])[['free','diff','rest','error']].mean())
g=p.groupby('j')[['free','diff','rest','error']].mean()
print(g);g.to_csv('decompose.csv')
b=p.query("j>=3").groupby('source')[['free','diff','rest']].mean()
print(b.round(3)); b.to_csv('by_family.csv')
print('all j>=3',b.mean())
for l in ['FF','CC']:
 r=pd.read_csv('../signal_'+l+'.csv').query("j==3");print(l,'shrink',sum(r.grad_z>0),r.scale_z.median())
