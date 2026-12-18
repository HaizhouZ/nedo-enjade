"""Instrument an isolated CUDA graph, replay model and backward only. No optimizer."""
import sys, os, json, inspect, textwrap, csv, numpy as np
from pathlib import Path
from dataclasses import asdict
import fb, torch
step=textwrap.dedent(inspect.getsource(fb.WorldBatch.step))
def insert(line,key):
 global step
 assert step.count(line)==1
 step=step.replace(line,len_indent(line)+"self.clock['"+key+"'].record()\n"+len_indent(line)+line.lstrip())
def len_indent(line):return line[:len(line)-len(line.lstrip())]
insert('    be=self.backend','start')
insert('    dx,hn=self.net','network')
insert('            self.local.before_trial','assembly')
insert('        be.load_proposal','recover')
insert('        be.advance(self.stage)','advance')
insert('        self.local.refresh(self.owners,2)','refresh')
insert('            q,g,balance','score')
insert('        for dst,src','history')
insert('        torch._foreach_zero_','backward')
step+="    self.clock['end'].record()\n"
ns=vars(fb).copy()
exec(compile(step,'<timed compiled step>','exec'),ns)
class TimedWorld(fb.WorldBatch):
 step=ns['step']
def test(family):
 cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
 root=Path(os.environ['NEDO_DATASET'])
 sm=fb.RecordedRolloutSampler([root/x for x in (root/'recorded_roots.txt').read_text().splitlines()],split='train',seed=317,online_physics=True,quadratic=True)
 sm.area=fb.Area()
 net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train()
 net.load_state_dict(torch.load('run/weights_050000.pt',map_location='cpu',weights_only=True)['network'])
 original=[p.detach().clone() for p in net.parameters()]
 with sm.area:
  batch=sm.sample_batch(family,batch_size=8,max_attempts=32)
  w=TimedWorld(batch,net,8)
 keys='start network assembly recover advance refresh score history backward end'.split()
 w.clock={name:torch.cuda.Event(enable_timing=True,external=True) for name in keys}
 ids=list(range(8))
 out=[]
 for fr in range(5):
  if fr:sm.reseed(batch,w.stage,continuous=False)
  w.prepare(ids,ids)
  for it in range(1,16):
   ok,finite,_a,_b=w.run(ids)
   if not fr:continue
   assert w.capture is not None
   w.clock['end'].synchronize()
   ts={a:w.clock[a].elapsed_time(w.clock[b]) for a,b in zip(keys,keys[1:])}
   out.append(dict(source=family,vertices=w.n,frame=fr,outer=it,accepted=sum(ok),finite=finite,total=w.clock['start'].elapsed_time(w.clock['end']),**ts))
 assert all(torch.equal(p,b) for p,b in zip(net.parameters(),original))
 with open('stages_'+family+'.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
 print('done',family,w.n,len(out),sum(v['accepted'] for v in out),[v['finite'] for v in out].count(True),{k:round(float(np.median([v[k] for v in out])),4) for k in ['total']+keys[:-1]},flush=True)
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):test(sys.argv[1])
