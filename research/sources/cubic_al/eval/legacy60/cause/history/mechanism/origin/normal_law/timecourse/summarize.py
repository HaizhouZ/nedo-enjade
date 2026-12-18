import numpy as np,pandas as pd,sys
def load(tag):
 x=pd.concat([pd.read_csv(f'{tag}_{law}.csv') for law in 'FC'],ignore_index=True)
 if tag=='panel':
  x=x[x['step']>50].copy()
  x=x[x.ck.isin(x.groupby('ck').size().loc[lambda a:a==1120].index)]
 print(tag,len(x),'rejected',sum(x.ok==0),'restore',x.restore.max(),'hook_err',(x.back-x.predicted).abs().max())
 x=x[(x.ok==1)&(x.dz>0)].copy()
 x['early']=x.j.between(2,5)
 x['desc']=(x.preZ<0)&(x.z0<0)
 x['mono']=(x.z0<=x.z50)&(x.z50<=x.z80)&(x.z80<=x.postZ)
 x['shrink']=x.postZ>0
 x['over']=x.desc&x.shrink&x.mono
 x['by80']=x.over&(x.z80>0)
 x['by50']=x.over&(x.z50>0)
 x['xyz']=(x.preXYZ<0)&(x.postXYZ>0)
 x['pressure']=x.back*x.over
 x['gradpos']=x.back.clip(lower=0)
 x['gradneg']=x.back.clip(upper=0)
 x['counter']=(x.zother>0)&x.desc&x.mono
 x['lost']=x.shrink&~x.over
 x['otherBig']=x.other>x.gain
 x['zero']=x.back==0
 x['growErr']=x.postNorm>x.preNorm
 x['stage']=pd.cut(x.j,[0,1,5,10,30],labels=['1','2-5','6-10','11-30'])
 return x
def stats(x,groups):
 cols='desc shrink over by80 by50 xyz counter back pressure gain other growErr'.split()
 return x.groupby(groups,observed=True)[cols].mean()
if __name__=='__main__':
 for tag in sys.argv[1:]:
  x=load(tag)
  y=stats(x,['law','stage'])
  print(y.round(4).to_string())
  y.to_csv(f'{tag}_stages.csv')
  if tag=='panel':
   z=stats(x[x.early],['ck','law'])
   z.to_csv('panel_windows.csv')
   t=z.unstack('law')
   print('F>C in panels')
   print((t.xs('F',axis=1,level=1)>t.xs('C',axis=1,level=1)).sum())
   print(z.loc[z.index.get_level_values(0).isin([10000,60000,70000,100000,500000])].round(3).to_string())
  else:
   y=stats(x.assign(window=(x.step-1)//100),['window','law'])
   y.to_csv(f'{tag}_windows.csv')
   print(y[['shrink','over','by80','xyz','back','pressure','gain']].round(4).to_string())
