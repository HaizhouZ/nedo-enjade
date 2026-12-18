"""Frozen old dual network, inference on the same 60 fixed trial starts. One intervention at a time."""
from pathlib import Path
import torch,sys,json,numpy as np
from training.nedo_fb import model,fb
from matched import read,fixed
@torch.no_grad()
def test(tag):
    net,_=read(tag)
    dest=Path('corrected/tail_test')/tag
    dest.mkdir(exist_ok=True,parents=True)
    original=model.tangent_activation
    for name,fn in [('control',original),('original-tanh',torch.tanh),('algebraic',lambda x:x*torch.rsqrt(1.+x*x))]:
        model.tangent_activation=fn
        r=fixed(net,False,dest)
        (dest/f'{name}.json').write_text(json.dumps(r,allow_nan=False))
        print(name,r['complete'],flush=True)
        for t in (1,5,10,15):
            rows=[x for x in r['records'] if x['valid'] and x['outer']==t]
            if rows:print(t,len(rows),*['%.5g'%np.median([x[k] for x in rows]) for k in ('step_m','force_rms_N','net_N','soc_J')],flush=True)
        torch.cuda.synchronize()
        import gc
        gc.collect()
    model.tangent_activation=original
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((5<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):test(sys.argv[1])
