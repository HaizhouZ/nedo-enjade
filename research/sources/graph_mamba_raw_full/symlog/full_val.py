from pathlib import Path
import arms,fb,sys,os
os.environ['EVAL_SCORE']='1'
from pd_validate import evaluate
arms.configure('log')
step=int(sys.argv[1])
d=Path(__file__).resolve().parent/'full'/sys.argv[2]
with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
    evaluate(d/f'weights_{step:06d}.pt',d/f'val_{step:06d}.json' )
