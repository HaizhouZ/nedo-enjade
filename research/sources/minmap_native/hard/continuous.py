from pathlib import Path
exec(Path('geometry.py').read_text().split('with ThreadPoolExecutor')[0])
def zup(a):return np.ascontiguousarray(a[..., [0,2,1]]*np.array([1,-1,1],dtype=np.float32))
body=zup(z['body'])
for tag in sys.argv[1:]:
 if tag=='M':q=np.load('../eval/long_pos_500000.npy',mmap_mode='r')
 if tag=='M50':q=np.load('../scales/low/long_pos_s50.npy',mmap_mode='r')
 if tag=='Mpcg':q=np.load('../rollout/minmap_15x20_settled.npz')['trial'][599:]
 if tag=='M50pcg':q=np.load('../rollout/minmap_s50_15x20_settled.npz')['trial'][599:]
 assert q.shape==(1201,13005,3)
 def run(j):
  raw=measure(np.vstack([q[j],body[j+600]]))
  gap=raw[:3]*1e6-[1000,1000,505]
  return [j+600,*gap,max(0,400-gap.min()),max(0,-gap.min()),*raw[3:]]
 with ThreadPoolExecutor(8) as pool:
  r=pd.DataFrame(pool.map(run,range(1,1201)),columns='frame self layers ball over physical xself xlayers xball'.split())
 r.to_csv(tag+'_long.csv',index=False)
 print(tag,len(r),sum(r.over>1),sum(r.over>10),sum(r.physical>1),sum(r[['xself','xlayers','xball']].sum(axis=1)>0),r.over.quantile([.5,.9,1]).round(2).values,flush=True)
