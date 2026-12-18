"""Optional, training-independent comparison using the last three evenly spaced checkpoints."""
from pathlib import Path
import sys,torch,json,math,numpy as np,gc
from training.nedo_fb.protocol import read as load,save,CONFIG
from matched import read,fixed,fb
root=Path('corrected')
def average(end):
    ks=[end-i*CONFIG.save_every for i in [2,1,0]]
    dest=root/'averaged'
    dest.mkdir(exist_ok=True)
    packets=[load(root/'run'/f'weights_{k:06d}.pt') for k in ks]
    assert [p['step'] for p in packets]==ks and all(p['init_seed']==317 for p in packets)
    state={k:torch.stack([z['network'][k] for z in packets]).double().mean(0).float() for k in packets[0]['network']}
    out=dest/f'mean3_{end:06d}.pt'
    save(out,step=end,network=state,init_seed=317,averaged_steps=ks)
    return out
@torch.no_grad()
def run(steps):
    for k in steps:
        packet=load(average(k))
        net,_=read(f'{k:06d}')
        net.load_state_dict(packet['network'])
        result=fixed(net,False,None)
        rows=[x for x in result['records'] if x['outer']==15 and x['valid']]
        (root/'averaged'/f'fixed_{k:06d}.json').write_text(json.dumps(result,allow_nan=False))
        print(k,result['complete'],*[np.percentile([x[key] for x in rows],[50,90]).round(8).tolist() for key in ('force_rms_N','net_N','soc_J') if rows],flush=True)
        torch.cuda.synchronize()
        gc.collect()
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run(map(int,sys.argv[1:]))
