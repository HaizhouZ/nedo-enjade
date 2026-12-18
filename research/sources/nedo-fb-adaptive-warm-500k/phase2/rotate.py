import os,time,json,cProfile,pstats,sys,random
from pathlib import Path
from dataclasses import asdict,replace
import fb,torch
torch.compiler.config.force_cudagraph_gc=False
cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
cfg=replace(cfg,train=replace(cfg.train,pool_size=8,batch_size=8))
torch.manual_seed(cfg.seed)
net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().train()
net.load_state_dict(torch.load('run/weights_180000.pt',map_location='cpu',weights_only=True)['network'])
def run():
    pool=fb.Pool(cfg,net,torch.device('cuda'),torch.Generator().manual_seed(cfg.seed))
    ids=list(range(8))
    for i in range(4):pool.world.run(ids)
    for fam in sys.argv[1:]:
        pr=cProfile.Profile()
        pool.queue.append(fam)
        t=time.monotonic();pr.enable()
        pool.rotate()
        a=time.monotonic()
        for _ in range(4):pool.world.run(ids)
        b=time.monotonic()
        for sample in pool.episodes:sample.can_continue=False
        pool.pending=set(ids)
        pool.prepare_pending()
        torch.cuda.synchronize()
        e=time.monotonic()
        pr.disable()
        print(fam, 'build', a-t,'replay',b-a,'new frame',e-b,flush=True)
        pr.dump_stats('phase2/'+os.getenv('MODE','old')+fam+'.dat')
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run()
