"""Isolated native line-search ablation. Change only the history committed to the GNN."""
from pathlib import Path
import json,sys,gc,torch,numpy as np
import matched
from training.nedo_fb import fb

@torch.no_grad()
def run(tags,long=False):
    root=Path('corrected/accepted_scale')
    for tag in tags:
        folder=root/tag
        folder.mkdir(parents=True,exist_ok=True)
        out=folder/('long_ls.json' if long else 'fixed_ls.json')
        if out.is_file():
            data=json.loads(out.read_text())
        else:
            net,step=matched.read(tag)
            data=(matched.continuous if long else matched.fixed)(net,True,folder,accepted_scale=True)
            data.update(model=tag,step=step,search=True,commit_scale=True)
            tmp=out.with_suffix('.tmp')
            tmp.write_text(json.dumps(data,allow_nan=False))
            tmp.replace(out)
            torch.cuda.synchronize()
            del net
            gc.collect()
        z=[x for x in data['records'] if x['valid'] and x['outer']==15]
        print(tag,data['complete'],*[np.percentile([x[k] for x in z],[50,90]).round(9).tolist() for k in ('force_rms_N','net_N','soc_J') if z],z[-1].get('angle_deg') if z else None,flush=True)

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        run([x for x in sys.argv[1:] if x!='--long'],'--long' in sys.argv[1:])
