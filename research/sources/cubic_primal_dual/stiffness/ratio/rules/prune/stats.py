from prune import *
def stats(tag,stage,frames=dev,prefix=''):
 d=load(tag,frames)
 rows=[]
 base=pd.DataFrame({k:dict(np.loadtxt(f'cache/{tag}_{k}.txt')) for k in frames}).T
 for name,sp in json.load(open(f'{tag}_{stage}.json')).items():
  src=Path(f'roll/{prefix}{stage}_{tag}_{name}.csv')
  if not src.exists():continue
  b=pd.read_csv(src).pivot(index='frame',columns='j',values='R').reindex(index=frames,columns=[1,3,5,10,15,30,50,100,150,200])
  z,cos=score(d,sp)
  er=np.abs(np.log(b/base[b.columns])).values
  e=er.mean()
  early=z[:,:15].mean()
  full=z.mean()
  n=(np.abs(sp['weight'][0]).sum(0)>0).sum()
  row=dict(name=name,n=n,ok=b[200].count(),early=early,full=full,cos=cos.mean(),delta=e,
    R15=b[15].median(),P15=b[15].quantile(.9),R200=b[200].median(),P200=b[200].quantile(.9),mx=b[200].max(),
    rank=.5*(early+full)-.22*e-.13*er[:,[4,-1]].mean()-.10*er[:,[4,-1]].max()-.006*n)
  rows.append(row)
 b=pd.DataFrame(rows).sort_values('rank',ascending=False)
 b.to_csv(f'{prefix}{stage}_{tag}_stats.csv',index=False)
 return b
if __name__=='__main__':
 for t in ['fb','prox']:
  for m in ['drop','small']:
   b=stats(t,m)
   print(t,m,b[['name','full','early','R15','R200','mx','rank']].head(7).round(3).to_string(index=False))
