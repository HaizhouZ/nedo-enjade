"""Replay the existing 27 reserved starts with the original LearnedOptimizer only."""
import sys,os
from pathlib import Path
dest=Path(__file__).resolve().parent
sys.path.insert(0,os.getcwd())
from old_eval import OldWorld,fb,validate,get_legacy,weights
from tune import calibrated
cfg=sys.argv[1]
def main(k):
    p=weights('twohead',k)
    old=get_legacy(p)
    assert old.net.input_encoder[0].in_features==9
    fb.WorldBatch=OldWorld
    validate.load_eval=lambda path,legacy=False:(old,k)
    with calibrated(old.net,cfg):
        for seed in (317,7421,2511):
            path=dest/'held'/cfg
            if seed!=317:path=path/f'seed{seed}'
            dst=path/f'{k:06d}.json'
            if not dst.exists():validate.evaluate(p,dst,seed=seed)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):main(int(sys.argv[2]))
