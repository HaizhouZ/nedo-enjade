"""Audit official-architecture weights using v2 test-time frame resets and protections."""
from legacy_pair import *
class OldWorld(fb.WorldBatch):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        change_graph(self)
def main(k):
    root=Path('twohead')
    name=f'{k:06d}'
    p=weights('twohead',k)
    old=get_legacy(p)
    validate.load_eval=rotation.load_eval=lambda *args,**kwargs:(old,k)
    fb.WorldBatch=OldWorld
    for seed in (317,7421,2511):
        path=root/'validation'
        if seed!=317:path=path/f'seed{seed}'
        dst=path/(name+'.json')
        if not dst.exists():validate.evaluate(p,dst,seed=seed)
    out=root/'rotation'/(name+'.json')
    if not out.exists():
        out.parent.mkdir(exist_ok=True,parents=True)
        try:rotation.rotate(p,out,ref,600)
        except RuntimeError as exc:
            if not out.is_file():raise
            print('recorded failed rotation',str(exc))
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main(int(sys.argv[1]))
