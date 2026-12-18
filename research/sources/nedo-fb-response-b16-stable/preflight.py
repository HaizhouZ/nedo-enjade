"""No optimizer or gradient step. Measure a readout projection on temporary clones only.
Use 16 fresh worlds from the training sampler to set the bounds, then freeze them.
No holdout observation is used to update anything.
"""
from pathlib import Path
import json,gc
import torch
from training.nedo_fb import fb
from training.nedo_fb.model import DualHead,CONFIG
from matched import fixed
import numpy as np
from probe import check
@torch.no_grad()
def main():
    torch.manual_seed(CONFIG.seed)
    net=DualHead().cuda().eval()
    wpool=fb.Pool(CONFIG,net,'cuda',torch.Generator().manual_seed(CONFIG.seed))
    w=wpool.world
    kwargs=dict(gradient=-w.force(),history=w.hist,pinned=w.mask,graph=w.graph,trace=True)
    candidates=dict(failed='../nedo-fb-response-b16/corrected/run/weights_050000.pt',
                    baseline='../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt')
    for tag,path in candidates.items():
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['network'])
        def record():
            d,_=net(**kwargs)
            assert d.isfinite().all() and (d.abs()<=net.next_scale.exp()).all()
            return net.readout_peaks.clone()
        before=record()
        proj=torch.cuda.CUDAGraph()
        with torch.cuda.graph(proj,stream=torch.cuda.current_stream()):net.project_observed()
        proj.replay()
        after=record()
        target=before.minimum(before.new_tensor([[2.4],[6.]]))
        torch.testing.assert_close(after,target,rtol=3e-5,atol=1.e-5)
        print(tag,wpool.source,'raw peak',before.tolist(),'projected',after.tolist(),flush=True)
        for name in ['direction_head','scale_head']:
            assert torch.isfinite(getattr(net,name)[-1].weight).all()
        check(net,'probe_'+tag)
        result=fixed(net,False,None)
        print('fixed',tag,result['complete'],flush=True)
        Path('logs/preflight_'+tag+'.json').write_text(json.dumps(result,allow_nan=False))
        assert result['complete']==60
        torch.cuda.synchronize()
        gc.collect()
    print('PASS',flush=True)
if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),fb.gpu.stream(fb.gpu.Stream(handle=stream.cuda_stream)):main()
