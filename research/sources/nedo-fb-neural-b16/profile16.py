import time,os,sys,json,gc
from training.nedo_fb import fb
from training.nedo_fb.model import build_model
from training.nedo_fb import optim
from training.nedo_fb.protocol import CONFIG as cfg
import torch,numpy as np

marks=['inputs','gnn_fwd','mask_pack','assembly','recover','advance','refresh','soc_score','gnn_bwd','stats']
import inspect,textwrap
src=textwrap.dedent(inspect.getsource(fb.WorldBatch.step))
for i,line in enumerate(['be = self.backend','out = self.net(','if train:\n        dx, views = out','valid = self.local.training_quadratic(self, full)','self.slope =','be.advance(self.stage)','self.stage(lambda o: self.local.contacts[o].apply(be.outputs','post = self.force()','sums, raw, unit =','grads = [p.grad for p in self.params]']):
    index=src.index(line)
    indent=src[src.rfind('\n',0,index)+1:index]
    src=src[:index]+f'self.marks[{i}].record()\n'+indent+src[index:]
src+='    self.marks[-1].record()\n'
exec(src,fb.__dict__)
fb.WorldBatch.step=fb.step
def main():
    torch.manual_seed(317)
    assert cfg.batch_size==16
    device=torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction((10<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.compiler.config.force_cudagraph_gc=False
    net=build_model(device).train()
    gen=torch.Generator().manual_seed(cfg.seed)
    opt=optim.GraphedOptimizers(optim.build_optimizers(net,cfg),net,device,cfg.batch_size)
    pool=fb.Pool(cfg,net,device,gen)
    batch=fb.Batch(pool)
    for scene,n in [(0,220),(1,70)]:
        if scene:
            del w
            pool.rotate()
        w=pool.world
        w.marks=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(len(marks)+1)]
        rows=[]
        for step in range(1,n+1):
            t=time.perf_counter()
            opt.set_lr(optim.learning_rate(cfg,step+220*scene))
            ids=torch.randperm(len(pool.episodes),generator=gen).tolist()
            completed,_,finite=batch.iterate_and_backward(pool.episodes,ids)
            u=time.perf_counter()
            accepted={i for i,_ in completed} if finite else set()
            for i in ids:
                if i not in accepted:pool.reset(i,step)
            if accepted:
                opt.step([p.grad for p in net.parameters()],cfg.batch_size)
                pool.accept_many(completed,step)
            v=time.perf_counter()
            pool.prepare_pending()
            end=time.perf_counter()
            if step>8:
                rows.append([a.elapsed_time(b) for a,b in zip(w.marks,w.marks[1:])]+[(u-t)*1e3,(v-u)*1e3,(end-v)*1e3,(end-t)*1e3,len(accepted),int(bool(accepted))])
            if step%90==0:batch.metrics()
        keys=marks+['replay_wall','update_submit','reseed','step_ms','valid','updated']
        report=dict(zip(keys,np.mean(rows,axis=0).round(4)))
        print(pool.source,w.n,'b16',len(rows),report,'steps/s',round(1000*report['updated']/report['step_ms'],2),'torch_peak',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        batch.metrics()
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
