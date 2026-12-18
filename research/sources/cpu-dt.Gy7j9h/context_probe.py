from sweep import *
import inspect
src=inspect.getsource(run).replace('range(1,51)','range(1,201)').replace('[1,10,20,30,50]','[1,20,50,100,150,200]').replace("out[f'mm{k}']=mm(e);","out[f'force{k}']=np.sqrt(np.mean((A@e)**2));out[f'mm{k}']=mm(e);")
exec(src)
weights=Path('../../cloud/f200')
which=int(sys.argv[2])
with open(f'ctx-{which}.csv','w') as f:
 w=None
 for i in [6,7,11,12,13,36,43,45,46][which::5]:
  obj=setup(i)
  for ck,path in [('base','weights.pt'),('online','online/arms-80.pt')]:
   a=torch.load(weights/path,map_location='cpu',weights_only=True)
   net.load_state_dict((a['mlp500'][0] if ck=='base' else a)['network'])
   for hz,ctx,stiff in [(30,30,1.),(30,300,1.),(300,300,1.),(300,30,1.),(30,30,.01),(30,300,.01)]:
    r=dict(ck=ck,**run(i,obj,hz,ctx,'net',stiff))
    if w is None:w=csv.DictWriter(f,fieldnames=r.keys());w.writeheader()
    w.writerow(r);f.flush()
  print(i,flush=True)
