import os
os.environ['FULL_FB']='1'
import evaluate as ev, panel, torch, sys, json
from pathlib import Path
from fb import gpu
step=int(sys.argv[1])
sys.argv=sys.argv[:1]
out=Path('eval_%06d'%step)
models={'frozen':Path('../official_fb/train/weights_500000.pt'),'chain':Path(f'train500/weights_{step:06d}.pt')}
models['matched']=Path(f'../official_fb/train/weights_{step:06d}.pt')
panel.EVAL_KEYS=list(models)
sys.argv.extend(models)
def path(key):return models[key]
ev.OUT=panel.OUT=out
ev.weights=panel.weights=path
out.mkdir(exist_ok=True)
(out/'models.json').write_text(json.dumps({k:str(p) for k,p in models.items()}))
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    ev.evaluate()
    panel.run()
