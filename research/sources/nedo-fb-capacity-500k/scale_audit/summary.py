import pandas as pd
import numpy as np
from pathlib import Path
r=Path(__file__).resolve().parent
direct=[];replays=[];training=[]
for arm in ['w96d1','w128d1']:
 d=r/arm
 x=pd.read_csv(d/'fp32.csv')
 i=x.index[x.eligible==0][0]
 x=x.loc[:i].copy()
 x=x[x.frame==x.frame.max()].copy()
 x['model']=arm
 x['max_factor']=x[['factor_'+a for a in 'xyz']].max(axis=1)
 x['scale_grad_norm']=np.linalg.norm(x[['bias_'+a for a in 'xyz']],axis=1)
 x['signal']=np.where(x.eligible==0,'masked',np.where(x.common_J>0,'shrink','grow'))
 assert (x.iloc[:-1].finite==1).all() and x.iloc[-1].scale_grad_norm==0
 print(x[['model','frame','j','before_N','after_N','peak_mm','common_J','scale_grad_norm','signal']].round(3).to_string(index=False))
 direct.append(x)
 t=pd.read_csv(d/'train_detail.csv');training.append(t)
 print(arm,len(t),int(t.valid.sum()),'zero slope',(t.valid.eq(1)&t.max_slope.eq(0)).sum(),'zero grad',(t.valid.eq(1)&t.grad_norm.eq(0)).sum())
 print(t.query('source=="human_layered" and sample==2 and outer in [1,3,7,8]')[['outer','valid','raw_common','grad_norm','max_slope','min_logit','status']].round(6).to_string(index=False))
 b=pd.read_csv(d/'branches.csv')
 obs=pd.read_csv(d/'observed.csv').set_index(['frame','j'])
 check=pd.read_csv(d/'check.csv')
 assert check.iloc[:,2:].abs().max().max()==0
 obs['model']=arm
 for k in ['quad','contact']:
    obs[k+'_common']=obs[[k+'_'+a for a in 'xyz']].sum(axis=1)
 for ch in ['all','x','y','z']:
    for eps in ([.0005,.002,.02] if ch=='all' else [.002]):
        p=b[b.axis.eq(ch)&b.log_delta.abs().eq(eps)].pivot(index=['frame','j'],columns='log_delta',values=['ok','rms_N','loss_J'])
        assert p['ok'].eq(1).all().all()
        obs[f'fd_{ch}_{eps}']=(p.loss_J[eps]-p.loss_J[-eps])/(2*eps)
        obs[f'rms_fd_{ch}_{eps}']=(p.rms_N[eps]-p.rms_N[-eps])/(2*eps)
 obs['max_factor']=obs[['factor_'+a for a in 'xyz']].max(axis=1)
 replays.append(obs.reset_index())
a=pd.concat(replays); a.to_csv(r/'replay.csv',index=False)
x=a.query('eligible==1')
for eps in [.0005,.002,.02]:
 fd=x[f'fd_all_{eps}']
 print(eps,'same',sum(fd*x.common_J>0),len(fd),'median delta',np.median(abs((fd-x.common_J)/x.common_J)), 'rms conflict',sum(x[f'rms_fd_all_{eps}']*x.common_J<0))
print('axes agree',sum((x[f'fd_{c}_0.002']*x['raw_'+c]>0).sum() for c in 'xyz'),len(x)*3)
pd.concat(direct).to_csv(r/'terminal_fp32.csv',index=False)
pd.concat(training).to_csv(r/'training_replay.csv',index=False)
