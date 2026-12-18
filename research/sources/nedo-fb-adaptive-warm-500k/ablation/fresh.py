from pathlib import Path
import fb,gc,torch
from pd_validate import evaluate
here=Path(__file__).resolve().parent
gc.collect();gc.freeze()
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    for arm,j in [('inward',154200),('inward',156600),('base',156600),('stable',156600)]:
        print('checking',arm,j,flush=True)
        evaluate(here/arm/f'weights_{j}.pt',here/arm/f'fresh_{j}.json')
        gc.collect()
