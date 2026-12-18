from stats import *
t=load('fb',test);rows=[]
for group in ['primary','extra']:
 for tag in ['fb','prox']:
  name='b85g12n12' if tag=='fb' else 'oldn10'
  old='ctrl5b97' if tag=='fb' else 'ctrl3b97'
  klist=test if group=='primary' else list(range(610,1191,20))
  base='all_' if group=='primary' else 'extra_'
  for method,path in [('original',f'../roll/test_{tag}_{old}.csv' if group=='primary' else f'roll/extra_drop_{tag}_base.csv'),('cold',f'roll/{"" if group=="primary" else "extra_"}test_{tag}_basemix.csv'),('feedback',f'roll/{base}cross_{tag}_16refitsame.csv'),('compact',f'roll/{"" if group=="primary" else "extra_"}test_{tag}_{name}.csv')]:
   if not Path(path).exists():continue
   a=pd.read_csv(path)
   b=a.pivot(index='frame',columns='j',values='R').reindex(klist)
   assert b[200].notna().sum()==30
   for j in [1,3,5,10,15,30,50,100,150,200]:
    q=b[j]
    rows.append([group,tag,method,j,q.median(),q.quantile(.9),q.max(),q.idxmax(),q.get(1075,float('nan'))])
out=pd.DataFrame(rows,columns='group contact method j median p90 worst frame_of_max f1075'.split())
out.to_csv('results.csv',index=False)
print(out[out.j.isin([15,200])].round(3).to_string(index=False))
scorecard=[]
for tag in ['fb','prox']:
 d=load(tag,test)
 for n,s in {**json.load(open(tag+'_test.json')),'original':json.load(open(tag+'_drop.json'))['base'],**({'feedback':json.load(open('fb_cross.json'))['16refitsame']} if tag=='fb' else {})}.items():
  z,c=score(d,s)
  scorecard.append([tag,n,z[:,:15].mean(),z.mean(),c.mean()])
sc=pd.DataFrame(scorecard,columns='contact name early full cos'.split());sc.to_csv('scores.csv',index=False);print(sc.round(4).to_string(index=False))
for label in ['cross','factor']:
 z=pd.concat({f.stem.split('_')[-1]:pd.read_csv(f).pivot(index='frame',columns='j',values='R')[200] for f in Path('roll').glob(label+'_fb_*.csv')},axis=1)
 z.T.to_csv(label+'.csv');print(z.T.round(2))
