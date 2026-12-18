import numpy as np,pandas as pd,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def fit(x,y,step,reg=.003):
 yr=[];er=[]
 for fold in range(6):
  t=(np.arange(len(y))//14//10)==fold
  xx=x.copy();yy=y.copy()
  for j in range(2,16):
   a=step==j
   xx[a]-=x[a&~t].mean(0)
   yy[a]-=y[a&~t].mean(0)
  xx/=xx[~t].std(0).clip(1.e-6)
  z=xx[~t]
  W=np.linalg.solve(z.T@z+np.eye(z.shape[1])*reg*len(z),z.T@yy[~t])
  yr.append(yy[t]); er.append(yy[t]-xx[t]@W)
 return 1-(np.vstack(er)**2).sum(0)/(np.vstack(yr)**2).sum(0).clip(1.e-14)
def run(tag):
 data=np.load(root/f'probe_{tag}.npz');meta=data['meta']
 v=pd.DataFrame(data['features'].astype(float),columns=data['labels'])
 p=pd.DataFrame(data['pred'].astype(float),columns=data['modes'])
 j=np.tile(np.arange(1,16),60)
 take=j>1
 p=p[take].reset_index(drop=True);v=v[take].reset_index(drop=True)
 j=j[take];h=data['latent'][take].astype(float)
 for k in ['p_rms','p_z_rms','d_rms','d_z_rms','g_peak','p_peak']:v[k]=np.log(v[k].clip(1e-9))
 v['logR']=np.log(meta[take,0]);v['logS']=meta[take,3];v['logDz']=v.d_z_rms+v.logS
 out=p.natural.to_numpy()[:,None]
 target=v.copy();target['ctrl']=out
 r2=fit(h,target.to_numpy().astype(float),j)
 scores=pd.Series(r2,index=target.columns).sort_values(ascending=False)
 print(tag,'decode',scores.round(2).head(18).to_dict())
 print('others',scores[['p_rms','g_l1l2','logR','logS','gd_loc','gd_cos','gp_cos','gd_zcos','d_z_rms','g_neighbor','d_neighbor']].round(3).to_dict())
 groups={'absolute':['logR','logS','logDz'],'ratio':['p_rms'],'rates':['g_z_rms','p_rms','p_z_rms'],'move':['d_rms','d_z_rms','d_z_abs','d_sat'],'shape':[k for k in v if k.startswith(('p_','g_')) and k not in ('p_rms','g_rms','p_z_rms','g_z_rms')],'pairs':[k for k in v if k.startswith(('gd_','gp_','pd_','yd_'))]}
 core=[k for k in v if k not in groups['absolute']+['g_rms']]
 for a in ['gd','gp','pd','yd']:
  groups[a]=[k for k in core if k.startswith(a+'_')]
 groups['all']=core
 for a in ['move','rates','shape','pairs']:
  groups['except_'+a]=[k for k in core if k not in groups[a]]
 explain=pd.Series({k:fit(v[t].to_numpy(),out,j)[0] for k,t in groups.items()})
 print('explain',explain.round(3).to_dict())
 corr=target.groupby(j).transform(lambda w:w-w.mean()).corr().ctrl.drop('ctrl')
 print('top correlations',corr.loc[corr.abs().nlargest(8).index].round(3).to_dict())
 eff=100*np.expm1(p.subtract(p.natural,axis=0))
 tests=pd.DataFrame({'abs_med':eff.abs().median(),'abs_p90':eff.abs().quantile(.9),'median':eff.median(),'abs_2_5':eff[j<=5].abs().median(),'abs_3':eff[j==3].abs().median()})
 print(tests.round(3).to_string())
 pd.DataFrame({'decode':scores,'correlation':corr}).to_csv(root/f'decode_{tag}.csv')
 tests.to_csv(root/f'test_{tag}.csv')
 explain.to_csv(root/f'groups_{tag}.csv')
if __name__=='__main__':
 for t in sys.argv[1:]:run(t)
