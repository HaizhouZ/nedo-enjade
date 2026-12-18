from pathlib import Path
import json,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
prior=pd.read_csv(root.parent/'l_rows.csv').pivot(index=['key','step'],columns='alg',values='post')
def dot(x,y):return np.einsum('tij,tij->t',x,y)
def norm(x):return np.sqrt(dot(x,x))
def div(a,b):return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
def optimum(g,ids):
 A=g[:,ids][:,:,ids];v=g[:,ids,0]
 scale=1/np.sqrt(np.maximum(A.diagonal(axis1=1,axis2=2),1e-90))
 M=A*scale[:,:,None]*scale[:,None,:]
 h=scale*v
 return np.sqrt(np.clip(1.-np.einsum('ti,tij,tj->t',h,np.linalg.pinv(M,hermitian=True,rcond=1e-9),h)/g[:,0,0],0,1))
def sample(seed,i):
 path=root/f'r{seed}'/f'{i:02}'
 meta=json.loads(path.with_suffix('.json').read_text())
 orig=json.loads((root.parent/f'l{seed}'/f'{i:02}.json').read_text())
 assert all(meta[k]==orig[k] for k in ['frame','src','path','physics'])
 key=seed*100+i
 with np.load(path.with_suffix('.npz')) as f: a={k:f[k].astype('d') for k in f}
 for model in ['nedo','base','B80_0']:
  assert np.array_equal(a[model+'_x'][0],a['nedo_x'][0])
  checks=[v for v in meta['rows'] if v['alg']==model]
  assert len(checks)==50 and all(t['ok'] for t in checks)
  np.testing.assert_allclose(norm(a[model+'_force'])*1000/np.sqrt(a['r'].shape[1]),[t['post'] for t in checks],rtol=2e-6,atol=1e-10)
 g=np.stack([t['gram'] for t in meta['rows'] if t['alg']=='nedo'])
 d=a['nedo_d'];b=a['b'];r=a['r']
 alpha=div(dot(b,d),dot(b,b))
 opt=div(norm(d-alpha[:,None,None]*b),norm(d))
 np.testing.assert_allclose(opt,optimum(g,[2]),atol=1e-7)
 local=np.maximum((b*d).sum(2),0)/np.maximum((b*b).sum(2),1e-90)
 projection=div(norm(d-local[:,:,None]*b),norm(d))
 signed=div(norm(np.where(d*r<=0,d,0)),norm(d))
 u,v,w=[a[k+'_x'][1:]-a[k+'_x'][0] for k in ('nedo','B80_0','base')]
 f,h,t=[a[k+'_force'] for k in ('nedo','B80_0','base')]
 k=1/np.sqrt(r.shape[1])
 s=prior.loc[key]
 assert (s.index==np.arange(1,51)).all()
 table=pd.DataFrame(dict(key=key,scene=meta['src'],file=Path(meta['path']).name,frame=meta['frame'],step=np.arange(1,51),
   fit=opt,fit_alpha=alpha,fit_fixed=div(norm(d-.8*b),norm(d)),fit_momentum=optimum(g,[2,3]),fit_graph=optimum(g,[2,3,4,5]),fit_local=projection,fit_positive=signed,
   npost=s.base.values,bpost=s.B80_0.values,nnew=norm(f)*1000*k,bnew=norm(h)*1000*k,nrep=norm(t)*1000*k,
   force_cos=div(dot(f,h),norm(f)*norm(h)),force_diff_mN=norm(f-h)*1000*k,force_repeat_mN=norm(f-t)*1000*k,
   trial_um=norm(u-v)*1e6*k,repeat_um=norm(u-w)*1e6*k,net_um=norm(u)*1e6*k,bj_um=norm(v)*1e6*k,
   trial_rel=div(norm(u-v),norm(u)),trial_cos=div(dot(u,v),norm(u)*norm(v)),step_um=norm(d)*1e6*k))
 af=dot(d,b).sum()/dot(b,b).sum()
 table['fit_joint']=np.linalg.norm(d-af*b)/np.linalg.norm(d)
 table['fit_each']=np.linalg.norm(d-alpha[:,None,None]*b)/np.linalg.norm(d)
 table['rel_path']=np.linalg.norm(u-v)/np.linalg.norm(u)
 table['rel_repeat']=np.linalg.norm(u-w)/np.linalg.norm(u)
 return table
d=pd.concat([sample(s,i) for s in [318,321,322,323] for i in range(27)],ignore_index=True)
d['fold']=np.maximum(d.npost/d.bpost,d.bpost/d.npost)
d['repeat_fold']=np.maximum(d.nnew/d.nrep,d.nrep/d.nnew)
d.to_csv(root/'paths.csv',index=False,float_format='%.11g')
print(d.isna().sum()[lambda x:x>0])
for col in ['fit','fit_graph','fit_local','fit_positive','trial_um','repeat_um','net_um','trial_rel','trial_cos','force_cos','fold','repeat_fold']:
 print(col,np.round(d.groupby('step')[col].quantile([.1,.5,.9]).unstack().loc[[1,5,15,30,50]].values,4).tolist())
print(d[d.step==1][['fit_joint','fit_each','rel_path','rel_repeat']].quantile([.1,.5,.9]))
print(d[d.step<=15][['fit','fit_fixed','fit_momentum','fit_graph','fit_local','fit_positive']].quantile([.1,.5,.9]))
print(d.groupby('key').rel_path.first().sort_values().iloc[[0,10,53,54,97,107]])
print(d.groupby('step').apply(lambda t:((t.npost>t.bpost)==(t.nnew>t.bnew)).sum(),include_groups=False).loc[[1,15,50]])
