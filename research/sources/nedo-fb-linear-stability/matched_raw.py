"""Run old and new architectures on exactly the same trial evaluation backend.
Strict weights. No inference-specific output replacement or rescaling.
"""
import torch,sys,hashlib,json,os,time
from pathlib import Path
from training.nedo_fb import fb,rotate,validate
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.scale_memory import NativeDual
from training.nedo_fb.model import load_eval
old=Path('../nedo-fb-natural-schur-soc-500k/run')
def reference():
    check=old/'weights_500000.pt'
    assert hashlib.sha256(check.read_bytes()).hexdigest()=='dd1160219532f39bc77e55ca3f90bae24718b39e58dc1018f86235d608b5e493'
    data=torch.load(check,map_location='cpu',weights_only=True)
    assert data['config']['network']==dict(width=96,depth=1,initial_scale=1e-4)
    assert CONFIG.arm=='native'
    net=NativeDual(CONFIG)
    net.load_state_dict(data['network'],strict=True)
    return net.eval().cuda(),500000
@torch.no_grad()
def main(tag,action):
    arm='native' if tag=='raw' else tag
    assert arm==CONFIG.arm
    w=Path('jobs')/arm/'run/weights_500000.pt'
    net,k=reference() if tag=='raw' else load_eval(w)
    assert k==500000 and not net.training
    out=Path('matched')/tag
    out.mkdir(exist_ok=True,parents=True)
    if action=='held':
        for seed in (317,7421,2511):
            file=out/f'held-{seed}.json'
            if not file.exists():validate.evaluate(None,file,seed=seed,reference=(net,k))
            ref=json.loads((Path('jobs/half/validation')/('' if seed==317 else f'seed{seed}')/'500000.json').read_text())
            def fp(data):return {r['family']:(r['frame'],r['clip'],r['fingerprint'],r['target_sha']) for r in data['records']}
            assert fp(ref)==fp(json.loads(file.read_text()))
        return
    f=out/f'rotation-{int(action)}.json'
    if f.exists():raise FileExistsError(f)
    t=time.monotonic()
    try:rotate.rotate(w,f,old/'rotation',600,reference=(net,k))
    except RuntimeError:
        if not f.exists():raise
    result=json.loads(f.read_text())
    result.update(model_source=tag,weights_sha=hashlib.sha256((old/'weights_500000.pt' if tag=='raw' else w).read_bytes()).hexdigest(),elapsed=time.monotonic()-t,device=torch.cuda.get_device_name(0))
    f.write_text(json.dumps(result,allow_nan=False))
    print('MATCH',tag,action,len(result['records']),result['records'][-1].get('angle_deg'),flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main(*sys.argv[1:])
