"""Re-evaluate the same held start with a longer budget. Never mixed with 50-outer scores."""
from pathlib import Path
import torch,os,json,sys
from training.nedo_fb import fb,validate
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.model import load_eval
@torch.no_grad()
def run(w):
    net,k=load_eval(w)
    root=w.parent.parent
    src=json.loads((root/f'validation/seed7421/{k:06d}.json').read_text())
    before=next(x for x in src['records'] if x['family']=='human_vto')
    d=Path(os.environ['NEDO_DATASET'])
    s=fb.RecordedRolloutSampler([d/p for p in (d/'recorded_roots.txt').read_text().splitlines()],split='val',seed=7421)
    s.test_hz=300
    for family in sorted(s.catalog):
        area=s.area=fb.Area()
        with area:
            sample=s.sample_batch(family,batch_size=1,max_attempts=32)[0]
            if family=='human_vto':
                b=fb.WorldBatch([sample],net,1)
                break
    meta=validate.metadata(sample,300)
    assert all(meta[z]==before[z] for z in ['fingerprint','target_sha','frame','clip','hz'])
    o=b.owners[0]
    assert o.linesearch is None
    o.pcg.initialize=o.pcg.solve=o.assembly.call_prefix=o.assembly.call_material=validate.no_assembly
    b.prepare([0],[0])
    rows=[]
    for j in range(1,201):
        b.run([0],train=False)
        rec=validate.trial_metrics(b)
        rows.append(dict(outer=j,**rec,scales_mm=(net.next_scale.exp().flatten()*1000).tolist()))
        if not rec['valid']:break
    dest=root/'tail'
    dest.mkdir(exist_ok=True)
    (dest/f'{k:06d}.json').write_text(json.dumps(dict(arm=CONFIG.arm,metadata=meta,step=k,rows=rows),allow_nan=False))
    print(CONFIG.arm,k,[(r['outer'],round(r.get('force_rms_N',-1),5)) for r in rows if r['outer'] in [1,15,30,50,75,100,150,200] or not r['valid']])
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):run(Path(sys.argv[1]))
