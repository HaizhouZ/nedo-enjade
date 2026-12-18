from pathlib import Path
import argparse,time,json,os
import numpy as np, torch
from solver import load,metadata,fb,ROOT
from training.nedo_fb import validate,rotate

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['rotate','fixed','held','inspect'],nargs='?',default='rotate')
    ap.add_argument('--profile',choices=['calibrated','bounded'],default='bounded')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--frames',type=int,default=600)
    args=ap.parse_args()
    root=args.out or ROOT/'reports'/f'{args.profile}-{time.time_ns()}'
    if args.mode=='inspect':
        print(json.dumps(metadata(load('cpu',profile=args.profile)),indent=2))
        return
    root.mkdir(exist_ok=True,parents=True)
    path=root/(args.mode+'.json')
    if path.exists():raise FileExistsError(f"Refusing to replace {path}")
    torch.cuda.set_per_process_memory_fraction(min(1.,(5<<30)/torch.cuda.get_device_properties(0).total_memory))
    with torch.no_grad(),fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        net=load(profile=args.profile)
        info=metadata(net)
        print(info,flush=True)
        t=time.monotonic()
        if args.mode=='rotate':
            rotate.rotate(None,path,ROOT/'assets',args.frames,net=net)
            report=json.loads(path.read_text())
            valid=report['complete']
            rows=report['records']
        elif args.mode=='fixed':
            from sphere60 import run
            with np.load(ROOT/'assets/starts.npz') as data:
                rows=run(net.profile,data['q'],data['initial'],net)
            rows15=[r for r in rows if r['outer']==15 and r['valid']]
            valid=len(rows15)==60
            path.write_text(json.dumps(dict(protocol=info,complete=valid,records=rows),allow_nan=False))
            rows=rows15
        else:
            rows=[]
            expected=json.loads((ROOT/'assets/held.json').read_text())
            for seed in [317,7421,2511]:
                p=root/f'held_{seed}.json'
                if p.exists() or p.with_suffix('.jsonl').exists():raise FileExistsError(p)
                validate.evaluate(None,p,seed=seed,net=net)
                packet=json.loads(p.read_text())
                assert packet['iterations']==50 and packet['hz']==300
                for x in packet['records']:
                    assert [x[y] for y in ('clip','frame','fingerprint','target_sha','hz')]==expected[f"{seed}/{x['family']}"]
                    rows.append(dict(x,seed=seed))
            last=[r for r in rows if r['outer']==50 and r['valid']]
            valid=len(last)==27
            path.write_text(json.dumps(dict(protocol=info,complete=valid,records=rows),allow_nan=False))
            rows=last
        torch.cuda.synchronize()
        print(path,'passed',valid,'valid results',len(rows),'seconds',round(time.monotonic()-t,2))
        if rows:print('trial force RMS p50,p90',np.percentile([r['force_rms_N'] for r in rows],[50,90]))
        if not valid:raise SystemExit(2)

if __name__=='__main__':main()
