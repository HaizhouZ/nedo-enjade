"""Separate, opt-in inference guard. No optimizer update. Verify the same physics inputs."""
import sys,torch,numpy as np,gc,json
from pathlib import Path
from matched import read,fixed,continuous,holdout,fb
from compare import held
@torch.no_grad()
def run(tag,tasks):
    net,step=read(tag)
    net.restart_on_geometry=True
    dest=Path('corrected/recovery')/tag
    dest.mkdir(exist_ok=True,parents=True)
    for name in tasks:
        if name=='held':
            holdout(net,step,dest)
            ref=held('old')[0]
            data=[]
            for seed in (317,7421,2511):
                records=json.loads((dest/f'holdout_{seed}.json').read_text())['records']
                for x in records:
                    assert ref[seed,x['family']]==tuple(x[k] for k in ['clip','frame','fingerprint','target_sha','hz'])
                data+=records
            print('restarts',[(x['family'],x['frame'],x['outer']) for x in data if x.get('restart')],flush=True)
            print('failures',[(x['family'],x['frame'],x['outer']) for x in data if not x['valid']],flush=True)
            vals=[v for v in data if v['outer']==50 and v['valid']]
        else:
            f=dest/f'{name}.json'
            if not f.exists():
                fn=continuous if name.startswith('long') else fixed
                d=fn(net,name.endswith('_ls'),dest)
                f.write_text(json.dumps(d,allow_nan=False))
            d=json.load(f.open())
            print('restarts_total',d['records'][-1]['restarts_total'],flush=True)
            vals=[v for v in d['records'] if v['outer']==15 and v['valid']]
        print(tag,name,len(vals),*[np.percentile([x[k] for x in vals],[50,90]).tolist() for k in ('force_rms_N','net_N','soc_J') if vals],vals[-1].get('angle_deg') if vals else None,flush=True)
        torch.cuda.synchronize()
        gc.collect()
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run(sys.argv[1],sys.argv[2:])
