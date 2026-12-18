"""Re-evaluate both input denominators at identical VTO states without committing the counterfactual."""
import json,torch,os
from pathlib import Path
from matched import read,fb,validate
from training.nedo_fb.model import free_rms,normalized_features
@torch.no_grad()
def main():
    data=Path(os.environ['NEDO_DATASET'])
    sampler=fb.RecordedRolloutSampler([data/t for t in (data/'recorded_roots.txt').read_text().splitlines()],split='val',seed=7421)
    sampler.test_hz=300
    area=sampler.area=fb.Area()
    net,_=read('bounded')
    alt,_=read('separate')
    assert sorted(sampler.catalog)[0]=='human_vto'
    with area:
        s=sampler.sample_batch('human_vto',batch_size=1,max_attempts=32)[0]
        w=fb.WorldBatch([s],net,1)
    meta=validate.metadata(s,300)
    previous=json.load(open('corrected/matched/bounded/holdout_7421.json'))['records'][0]
    assert all(previous[k]==meta[k] for k in ['clip','fingerprint','target_sha','hz','frame'])
    w.prepare([0],[0])
    s.owner.pcg.initialize=s.owner.assembly.call_prefix=s.owner.assembly.call_material=validate.no_assembly
    rows=[]
    for k in range(1,51):
        h=w.hist
        g=-w.force()
        args=g,h[...,:3],h[...,3:6],free_rms(g,w.mask),h[:,:1,6:9].exp(),w.mask[None,:,None]
        p,q=[normalized_features(*args,independent=b)[...,:3].norm(dim=-1) for b in (False,True)]
        u,v=[z(gradient=g,history=h,pinned=w.mask,graph=w.graph) for z in (net,alt)]
        frac=(q>1.5*p).float()
        mass=g.square().sum(-1)
        row=dict(outer=k,feature_boosted_fraction=frac.mean().item(),boosted_force_share=((frac*mass).sum()/mass.sum()).item(),feature_rms_ratio=(q.norm()/p.norm()).item(),relative_change_of_proposal=((v-u).norm()/u.norm()).item())
        w.run([0],train=False)
        row.update(validate.trial_metrics(w))
        rows.append(row)
        if not row['valid']:break
    Path('corrected/paired_vto.json').write_text(json.dumps(rows,indent=2))
    for x in rows[5:16]:
        print(x['outer'],*[round(x[k],4) for k in ['feature_boosted_fraction','boosted_force_share','feature_rms_ratio','relative_change_of_proposal']],x['valid'])
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
