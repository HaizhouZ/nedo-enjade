"""Measure both head gradients under the real merit on the fixed 60 trials.
No optimizer step. For both heads check PyTorch backward against the explicit
per-sample normalized cotangent and final activation derivative, including clamps.
"""
import math,sys,json,csv
from pathlib import Path
from training.nedo_fb.model import tails
import numpy as np
import torch
from matched import read,prepare,source,History,LearnedOptimizer,fb,CONFIG

def legacy_forward(self,*,gradient,history,pinned,graph,q=None,trace):
    h=History(history[...,:3],history[...,3:6],
        torch.where(history[:,:1,9:]>0,history[:,:1,6:9],math.log(self.initial_scale)))
    d,nxt=LearnedOptimizer.forward(self,gradient=gradient,history=h,pinned=pinned,graph=graph)
    self.next_scale=nxt.log_scale.detach()
    return (d,None) if trace else d

def run(tag):
    old=tag=='old'
    net,_=read(tag)
    if old:net.forward=legacy_forward.__get__(net)
    net.train()
    original=[p.detach().clone() for p in net.parameters()]
    dest=Path('corrected/gradients')
    dest.mkdir(exist_ok=True)
    area,clip,sample,w=prepare(net,False,False,training_probe=True)
    buf={}
    def hook(key):
        def forward(mod,inputs,val):
            y=val[0] if key=='d' else val
            buf[key]=y.detach()
            def record(g):
                buf[key+'_grad']=g.detach()
            y.register_hook(record)
        return forward
    def inputs(mod,args,kw):
        h=kw['history']
        buf['peak']=kw['gradient'].abs().flatten().argmax().view(1)
        buf['cold']=(h[...,:6]==0).all()
        buf['logs']=torch.where(h[:,:1,9:]>0,h[:,:1,6:9],math.log(net.initial_scale))
    net.register_forward_pre_hook(inputs,with_kwargs=True)
    for layer,key in [(net,'d'),(net.direction_head[-1],'dir'),(net.scale_head[-1],'ctrl')]:
        layer.register_forward_hook(hook(key))
    def norm(x):
        scale=x.abs().amax()
        x=x/torch.where(scale>0,scale,torch.ones_like(scale))
        return x/x.norm().clamp_min(1.e-30)
    def peak(x):
        return x.flatten().index_select(0,buf['peak'])[0]
    def step():
        w.step(True)
        z=buf['ctrl']
        T=1 if old else torch.where(buf['cold'],float(CONFIG.cold_temperature),1.)
        if not old:
            z=torch.where(buf['cold'],(z-math.log(3))/T+math.log(3),z)
        ctrl=2*(tails.scale(z*.5) if net.tail_calibration else torch.tanh(z*.5))-1
        slope=(tails.scale_slope(z*.5) if net.tail_calibration else 1.-torch.tanh(z*.5).square())/T
        floor=(buf['logs']+ctrl)<-20.
        inc=norm((buf['d_grad']*buf['d']).sum(1,keepdim=True).masked_fill(floor,0.))
        sc=buf['ctrl_grad']
        dg=buf['dir_grad']
        g=norm(buf['d_grad']*net.next_scale.exp()).view_as(dg)
        ds=tails.unit_slope(buf['dir']) if net.unit_calibration else tails.direction_slope(buf['dir']) if net.tail_calibration else 1.-torch.tanh(buf['dir']).square()
        return torch.stack([w.result[0],w.result[1],buf['d_grad'].norm(),dg.norm(),sc.norm(),
            net.direction_head[-1].weight.grad.norm(),net.scale_head[-1].weight.grad.norm(),
            peak(ds),peak(g).abs(),peak(dg).abs(),slope.amin(),slope.amax(),(slope==0).sum(),
            floor.sum(),(dg-ds*g).abs().amax(),(sc-slope*inc).abs().amax(),w.diagnostics[4],
            w.diagnostics[2]+w.diagnostics[3],w.moved[0]])
    names='valid finite seed dir_grad scale_grad dir_weight scale_weight peak_slope peak_in peak_out ctrl_min ctrl_max ctrl_zero_axis floor dir_err ctrl_err force_N soc_J step_m'.split()
    starts=np.load(source)['initial']
    def reset(frame):
        sample.probe.prepare(frame)
        w.prepare([0],[0])
    reset(605)
    step()
    step()
    graph=torch.cuda.CUDAGraph()
    with fb.gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        result=step()
    rows=[]
    for i,frame in enumerate(range(605,1201,10)):
        reset(frame)
        assert abs(starts[i]-w.backend.trials[0][:w.n].cpu().numpy()).max()<1.e-6
        for t in range(1,16):
            graph.replay()
            v=result.tolist()
            row=dict(frame=frame,t=t,**dict(zip(names,v)))
            rows.append(row)
            if not row['valid']:break
            assert row['finite'] and np.isfinite(v).all(),row
            assert row['dir_err']<5.e-5 and row['ctrl_err']<5.e-5,row
    assert all(torch.equal(y,x) for y,x in zip(original,net.parameters()))
    with (dest/f'{tag}.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    stats={}
    for when in ('all','first','rest'):
        v=[x for x in rows if x['valid'] and (when=='all' or (x['t']==1)==(when=='first'))]
        stats[when]=dict(n=len(v),small_peak=sum(x['peak_slope']<.02 for x in v),
            scale_low=sum(x['scale_grad']<1e-4 for x in v),scale_zero=sum(x['scale_grad']==0 for x in v),
            floor=sum(x['floor']>0 for x in v),scale_zero_axis=sum(int(x['ctrl_zero_axis']) for x in v),
            max_err=max([max(x['dir_err'],x['ctrl_err']) for x in v],default=None),
            medians={k:float(np.median([x[k] for x in v])) for k in ['dir_grad','scale_grad','dir_weight','scale_weight','peak_in','peak_out','force_N','soc_J']} if v else {})
    (dest/f'{tag}.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(tag,stats['all'],flush=True)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),fb.gpu.stream(fb.gpu.Stream(handle=stream.cuda_stream)):
        run(sys.argv[1])
