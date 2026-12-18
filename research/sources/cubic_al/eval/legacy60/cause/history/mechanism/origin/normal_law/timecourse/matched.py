from summarize import *
def fixed(tag):
 x=load(tag)
 raw=[pd.read_csv(f'{tag}_{m}_inputs.csv',header=None) for m in 'FC']
 frames=raw[0][0].value_counts()
 complete=set(frames[frames==64].index)
 for df in raw:
  counts=df[0].value_counts()
  complete&=set(counts[counts==64].index)
  for k,a in df[df[0].isin(complete)].groupby(0):
   assert df.iloc[:64,1:].equals(a.iloc[:,1:].reset_index(drop=True))
 assert raw[0].iloc[:64].equals(raw[1].iloc[:64])
 x=x[x.ck.isin(complete)]
 keys=['ck','step','id','frame','path','j']
 x=x[x.groupby(keys).ok.transform('size')==2]
 x['scene']=tag
 print('matched',len(x), 'maxerr',np.abs(x.back-x.predicted).max(),'refresh',x.restore.max())
 return x
def summary(x):
 x=x.copy()
 x['strong']=x.by50*x.back
 x['pos']=x.back.clip(lower=0)
 x['extra']=(x.zother>0)&(x.z0<0)&(x.preZ<0)&x.mono
 x['tanhzero']=x.back==0
 x['backok']=x.over&(x.back>0)
 x['cross']=x.desc&x.shrink
 cols='over by80 by50 xyz back pressure strong pos growErr extra cross backok'.split()
 print(x.groupby(['law','stage'],observed=True)[cols].mean().round(4).to_string())
 q=x[x.early].copy()
 a=q.groupby(['scene','ck','law'])[cols].mean()
 a.to_csv('checkpoints.csv')
 b=q.groupby(['ck','law'])[cols].mean()
 b.to_csv('all_checkpoints.csv')
 u=b.unstack('law')
 diff=u.xs('F',axis=1,level=1)-u.xs('C',axis=1,level=1)
 print('N',q.groupby('law').size())
 print(q.groupby('law')[cols].mean().round(4).to_string())
 print(q.groupby(['scene','law'])[cols].mean().round(4).to_string())
 print('wins', (diff>0).sum().to_dict())
 print('time')
 y=q.groupby([pd.cut(q.ck,[0,50000,60000,100000,250000,500000]),'law'],observed=True)[cols].mean()
 print(y[['over','by50','back','strong','extra']].round(4).to_string());y.to_csv('epochs.csv')
 from pathlib import Path
 r=pd.read_csv(Path('../../../../gain_history.csv'))
 r=r.set_index('step')
 r['gap']=np.log(r.C/r.F)
 w=diff.join(r[['gap']])
 print('correlation with gap, next gap change')
 print(w.corr().gap.round(3).to_dict())
 print(w.corrwith(w.gap.diff().shift(-1)).round(3).to_dict())
 print(w.loc[w.index.isin([60000,70000,500000]),['over','by50','back','gap']].round(3))
 print('n',len(w))
if __name__=='__main__':summary(pd.concat([fixed(t) for t in sys.argv[1:]],ignore_index=True))
