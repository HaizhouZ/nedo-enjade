import time,statistics,torch,os,numpy as np
from training.nedo_fb import fb
from training.nedo_fb.fixed_sampler import _RecordedStateUpload
from training.nedo_fb.model import build_model
from training.nedo_fb.protocol import read,CONFIG
from training.nedo_fb.transition_graph import launch
from training.nedo_fb.policy import local_units
def reset(probe,frame,upload):
    upload(*probe.clip.timestep(frame,1/probe.hz))
    o,h=probe.owner,probe.history
    def record():
        for a,c in probe.scratch:a.copy_(c)
        for a in (h.control, o.plane.data.active, o.plane.data.state):a.zero_()
        h.free_count.fill_(h.free.shape[-1])
        h.order_rank.fill_(-1)
        o.integration.status[:,2:].zero_()
        o.begin_frame()
        o.refresh_outer(1)
    launch(o,"cold_reset",record)
def main():
    torch.manual_seed(317)
    ck=read(CONFIG.probe+'/run/checkpoint.pt')
    net=build_model('cuda',ck).train()
    p=fb.Pool(CONFIG,net,'cuda',torch.Generator().manual_seed(317))
    p.rotate()
    w=p.world
    ids=list(range(8))
    inputs={s.owner:(s.probe,s.check['frame'],_RecordedStateUpload(s.probe)) for s in w.samples}
    def prep(method):
        def restore(o):
            probe,f,u=inputs[o]
            if method: reset(probe,f,u)
            else:probe.prepare(f,upload=u)
        w.stage(restore)
        w.prepare(ids,ids)
        torch.cuda.synchronize()
    def snap():
        return [w.force().clone(),torch.stack([t[:w.n] for t in w.backend.trials]),torch.stack(w.contact_stiffness),torch.stack(w.status)]
    def diff(x,y):
        return [round(float((a-b).float().norm()/b.float().norm().clamp_min(1e-16)),6) for a,b in zip(x,y)]
    w.run(ids)
    w.run(ids)
    prep(False)
    expected=snap()
    w.run(ids)
    post=snap()
    print('test',ck["step"],p.source,w.n,flush=True)
    for fast in (False,True,False,True):
        times=[]
        for i in range(9):
            t=time.perf_counter()
            prep(fast)
            t1=time.perf_counter()
            if i==0:print('pre',fast,diff(snap(),expected))
            t2=time.perf_counter()
            w.run(ids)
            t3=time.perf_counter()
            if i==0:print('post',fast,diff(snap(),post))
            else:times.append([(t1-t)*1000,(t3-t2)*1000])
        print('method',fast,'reset+prepare ms, captured train without optimizer ms',np.median(times,axis=0),flush=True)
    grad=-w.force()
    ok=w.valid(grad)
    grad=torch.where(ok[:,None,None],grad,0.)
    q=local_units(w.context,torch.stack(w.contact_stiffness)) if net.physics else None
    def neural():
        x,v=net(gradient=grad,history=w.hist,q=q,graph=w.graph,pinned=w.mask,trace=True)
        fb.balanced_vjp(x,v,grad)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        neural()
        capture=torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture,stream=stream):
            neural()
        for _ in range(3):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
            for i in range(8):capture.replay()
            end.record()
            end.synchronize()
            print('captured model forward/backward ms',start.elapsed_time(end)/8)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
