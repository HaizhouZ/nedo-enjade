"""Exercise the actual resume path, in an isolated output directory."""
import os,sys
from pathlib import Path
import torch,fb,train,shutil,json
assert 'phase2/fast/' in fb.__file__
d=Path('phase2/smoke')
d.mkdir(exist_ok=True)
shutil.copyfile('run/checkpoint.pt',d/'checkpoint.pt')
s=fb.torch.load(d/'checkpoint.pt',weights_only=True,map_location='cpu')
print('loaded',s['step'],s['pool']['source'],s['pool']['queue'][-1])
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    train.train(d, s['step']+111)
