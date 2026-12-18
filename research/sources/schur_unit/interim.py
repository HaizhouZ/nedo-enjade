import os,sys,json
os.environ['FULL_FB']='1'
import evaluate as ev, panel
from pathlib import Path
from fb import gpu,torch
step=int(sys.argv[1])
out=Path(f'eval_{step:06d}')
models={key:Path(base)/f'weights_{step:06d}.pt' for key,base in [('merit','../merit_unit/train500'),('schur','train500'),('frozen','../official_fb/train')]}
for p in models.values():assert p.is_file(),p
panel.EVAL_KEYS=list(models)
sys.argv[1:]=models.keys()
ev.OUT=panel.OUT=out
ev.weights=panel.weights=models.__getitem__
out.mkdir(exist_ok=True)
(out/'models.json').write_text(json.dumps({k:str(p) for k,p in models.items()}))
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    ev.evaluate()
    panel.run()
