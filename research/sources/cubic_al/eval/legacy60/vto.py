from evaluate import *
from fb import Area,RecordedRolloutSampler
import hashlib,dataclasses
class WorldBatch(fb.WorldBatch):
    def __init__(self,*args):
        super().__init__(*args)
        self.bound=[]
        for i,o in enumerate(self.owners):
            pos=torch.from_dlpack(o.integration.positions).view(-1,3)
            trial=self.backend.trials[i]
            anchor=self.backend.anchors[i]
            stats=torch.zeros(3,device=pos.device)
            self.bound.append(stats)
            def checked(pos=pos,trial=trial,anchor=anchor,stats=stats,fn=self.backend.force[o]):
                stats[0].add_(1)
                stats[1].copy_(torch.maximum(stats[1],(pos-trial).abs().amax()))
                stats[2].add_(((trial-anchor).abs().amax()>1e-6).float())
                fn()
            self.backend.force[o]=checked

out=Path(__file__).resolve().parent
paths={'embed500':Path('train/weights_500000.pt')}
@torch.no_grad()
def run():
 d=next(Path('../..').glob('publish.*/dataset')).resolve()
 roots=[d/x for x in (d/'recorded_roots.txt').read_text().splitlines()]
 sampler=RecordedRolloutSampler(roots,split='val',seed=318,online_physics=True)
 assert sorted(sampler.catalog)[0]=='human_vto'
 net=LearnedOptimizer().cuda().eval()
 sampler.area=Area()
 with sampler.area:
  batch=sampler.sample_batch('human_vto',batch_size=3,max_attempts=32,order_seed=318)
  state=WorldBatch(batch,net,3)
 ref=[r for r in json.load(open('../fb_tail/eval400000/panel.json')) if r['model']=='frozen' and r['src']=='human_vto']
 assert [(str(s.recorded_path),int(s.check['frame'])) for s in batch]==[(r['path'],r['frame']) for r in ref]
 meta=dict(seed=318,frames=[dict(path=str(s.recorded_path),frame=int(s.check['frame']),physics=dataclasses.asdict(s.physics)) for s in batch],sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()})
 refdata=json.loads(Path('../vto_fixed/manifest.json').read_text())
 assert refdata['frames']==meta['frames'], (refdata['frames'],meta['frames'])
 for rep in range(5):
  for key in np.roll(list(paths),rep*3):
   dest=out/f'{rep}-{key}.json'
   if dest.exists():continue
   net.load_state_dict(torch.load(paths[key],map_location='cpu',weights_only=True)['network'])
   for s in batch:s.probe.prepare(s.check['frame'])
   state.prepare([0,1,2],[0,1,2])
   active=[True]*3;rs=[]
   for j in range(50):
    pause_if_requested(torch.cuda.synchronize)
    ok,_,post,pre=state.run([0,1,2],train=False)
    if not j:
     rs.append(pre)
    active=[x and bool(y) and bool(np.isfinite(v)) for x,y,v in zip(active,ok,post)]
    rs.append([v if flag else None for flag,v in zip(active,post)])
   checks=torch.stack(state.bound).tolist()
   assert all(err==0 and (not valid or n==51) for (n,err,_),valid in zip(checks,active)),checks
   for x in state.bound:x.zero_()
   print(rep,key,active,np.median(np.array(rs,float)[41:],0),flush=True)
   dest.write_text(json.dumps(dict(trial_checks=checks,curves=list(zip(*rs))),allow_nan=False))
if __name__=='__main__':
 with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run()
