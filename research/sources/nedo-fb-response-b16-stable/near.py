"""Paired trajectory diagnostics for immutable checkpoints. No parameter update."""
import sys,json,collections,math
from pathlib import Path
import torch,numpy as np
from matched import read,prepare,source,fb,trial_metrics,CONFIG
def checkpoint(k):
    if k=='live':
        from training.nedo_fb.model import load_eval
        return load_eval('corrected/run/checkpoint.pt')
    return read(k)
@torch.no_grad()
def run(args):
    out=Path('corrected/near')
    out.mkdir(exist_ok=True)
    net,_=read('050000')
    area,clip,sample,w=prepare(net,False,False)
    starts=np.load(source)['initial']
    tap={}
    def capture(_,args,kwargs,d):
        hist=kwargs['history']
        prev=torch.where(hist[:,:1,9:]>0,hist[:,:1,6:9],math.log(net.initial_scale))
        stat=torch.cat([net.next_scale.reshape(3),(net.next_scale-prev).reshape(3),d.abs().amax((0,1))])
        if 'out' not in tap:tap['out']=torch.empty_like(stat)
        tap['out'].copy_(stat)
    net.register_forward_hook(capture,with_kwargs=True)
    for tag in args:
        donor,step=checkpoint(tag)
        if tag=='live':tag=f'{step:06d}'
        net.load_state_dict(donor.state_dict(),strict=True)
        rows=[]
        for j,k in enumerate(range(605,1201,10)):
            sample.probe.prepare(k)
            w.prepare([0],[0])
            assert abs(starts[j]-w.backend.trials[0][:w.n].cpu().numpy()).max()<1.e-6
            for t in range(1,16):
                ok=w.run([0],train=False)[0][0]
                metric=trial_metrics(w)
                r=tap['out'].tolist()
                rows.append(dict(frame=k,outer=t,logs=r[:3],control=r[3:6],max_d=r[6:],**metric))
                if not metric['valid']:break
        valid=[x for x in rows if x['outer']==15 and x['valid']]
        print(tag, len(valid), 'first8 sum ctrl',np.round(np.median([np.sum([x['control'] for x in rows if x['frame']==k and x['outer']<=8],0) for k in range(605,1201,10)],0),2),'force/net',*[round(float(np.median([x[key] for x in valid])),4) for key in ('force_rms_N','net_N') if valid],flush=True)
        (out/f'{tag}.json').write_text(json.dumps(rows,allow_nan=False))
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run(sys.argv[1:])
