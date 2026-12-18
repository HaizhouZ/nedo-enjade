from models import *
import os,sys,gc,json,dataclasses
sys.path.insert(0,str(root.parents[1]))
import check as c
import enjade
assert str(Path(enjade.__file__).resolve()).startswith(os.environ['ENJADE_ROOT']+'/')
print(enjade.__file__)
law=sys.argv[1]
if law!='fb':assert Path.cwd()==out/versions[law]
from paired import replay
replay.weights.update(json.loads((root/'weights.json').read_text()))
os.environ.update(STEPS='15',FIT_PATHS='1')
def run():
 nets={k:loadnet(k,c.LearnedOptimizer) for k in (paths if law=='fb' else [law])}
 d=next(out.parent.glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 for seed in map(int,sys.argv[2:]):
  sampler=c.RecordedRolloutSampler(roots,split='val',seed=seed,online_physics=True,quadratic=True)
  for i,src in enumerate(sorted(sampler.catalog)):
   sampler.area=c.Area()
   with sampler.area: batch=sampler.sample_batch(src,batch_size=3,max_attempts=32,order_seed=seed+i)
   for j,s in enumerate(batch):
    id=3*i+j
    meta=dict(frame=int(s.check['frame']),path=str(s.recorded_path),src=src,physics=dataclasses.asdict(s.physics))
    prev=json.loads((root.parent/f'rfb_{seed}/{id:02}.json').read_text())
    assert all(meta[k]==prev[k]for k in meta)
    for key,net in nets.items():
     os.environ['ALGS']='base '+' '.join(f'{key}/{alg}' for alg in ('BlockHB','graphJac','adaptiveGraph','adaptiveClip'))
     folder=root/law/f'p{key}_{seed}'
     folder.mkdir(parents=True,exist_ok=True)
     os.environ['FOLDER']=str(folder)
     path=folder/f'{id:02}.json'
     if path.exists():continue
     records=c.test(s,net,id)
     path.write_text(json.dumps(dict(**meta,rows=records),default=str))
    print('completed',law,seed,id,src)
   c.torch.cuda.synchronize()
   del s,batch
   gc.collect()
stream=c.torch.cuda.Stream()
with c.torch.no_grad(),c.torch.cuda.stream(stream),c.gpu.stream(c.gpu.Stream(handle=stream.cuda_stream)):run()
