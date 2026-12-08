"""Stratified draws for new worlds and in-place updates for fresh motion windows."""
import math
from dataclasses import replace

def strata(rng, count):
    # Keep the same stratum when a candidate is rejected.
    columns=[]
    for _ in range(3):
        ids=list(range(count))
        rng.shuffle(ids)
        columns.append(ids)
    return list(zip(*columns, [count]*count))

def contact_draw(clip, p, rng):
    size=len(clip.fixed)+1
    table=[[0.0]*size for _ in range(size)]
    sampled=[]
    end=size-int(getattr(clip,'meta',{}).get('family','').startswith('human'))
    for i,(_,fixed,_) in enumerate(clip.fixed):
        for j in range(i,end):
            if fixed and (j==size-1 or clip.fixed[j][1]):
                continue
            mu=0.0 if rng.random()<.05 else rng.uniform(0,2)
            table[i][j]=table[j][i]=mu
            sampled.append(mu)
    clip.friction_pairs=tuple(map(tuple,table))
    clip.sampled_friction=tuple(sampled)
    clip.fb_scale=rng.uniform(50,150)
    free=next(i for i,(_,fixed,_) in enumerate(clip.fixed) if not fixed)
    return replace(p,friction=table[free][free],fb_width=p.gap*rng.uniform(.05,.95))

def refresh_window(sample,rng):
    """Only change values fetched dynamically by the compiled response kernels."""
    import numpy as np
    import torch
    from enjade.common import runtime as gpu
    from enjade.common.fields import Field
    probe=sample.probe
    clip=probe.clip
    p=sample.physics=contact_draw(clip,sample.physics,rng)
    n=len(clip.fixed)+1
    with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
        if not hasattr(sample,'contact_upload'):
            ints=torch.from_dlpack(probe.owner.integration.integers)[0]
            off=int(probe.world.header[Field.pair_table])+1+len(clip.rest)
            assert off>1+len(clip.rest) and Field.plane_width==Field.mesh_width+1
            host=torch.empty(3+n*n,dtype=torch.float32,pin_memory=True)
            sample.contact_upload=(host,ints[Field.fb_inverse:Field.fb_inverse+1],
                ints[Field.mesh_width:Field.plane_width+1],ints[off:off+n*n])
        host,scale,width,table=sample.contact_upload
        h=host.numpy()
        h[:3]=(1.0/clip.fb_scale,p.fb_width,p.fb_width)
        h[3:].reshape(n,n)[:]=clip.friction_pairs
        bits=host.view(torch.int32)
        scale.copy_(bits[:1],non_blocking=True)
        width.copy_(bits[1:3],non_blocking=True)
        table.copy_(bits[3:],non_blocking=True)
        if not getattr(refresh_window, "checked", False):
            actual = torch.cat((scale,width,table)).cpu()
            if not torch.equal(actual,bits):
                raise RuntimeError("Contact redraw did not reach the solver inputs")
            refresh_window.checked=True
            print("Cold-window FB scale, widths and pair table verified on GPU",flush=True)
    # The seed status read synchronizes these copies before the host buffer is reused.

def coverage(samples):
    clips=[s.probe.clip for s in samples]
    if not all(hasattr(c,'sampled_friction') for c in clips):
        return {}
    mats=[c.materials[i] for c in clips for _,fixed,i in c.fixed if not fixed]
    fields={k:[m[k] for m in mats] for k in ('young','density','thickness','bending_modulus',
            'membrane_damping_time','bending_damping_time')}
    fields.update({k:[getattr(s.physics,k) for s in samples] for k in ('hz','gap','fb_width')})
    fields.update(dt_ms=[1000/x for x in fields['hz']],fb_scale=[c.fb_scale for c in clips],
        friction=[v for c in clips for v in c.sampled_friction],
        compliant_fraction=[s.physics.fb_width/s.physics.gap for s in samples])
    result={}
    for k,v in fields.items():
        result['physics/'+k+'_min']=min(v)
        result['physics/'+k+'_max']=max(v)
        result['physics/'+k]=sum(v)/len(v)
    result['physics/contact_draws']=sum(not s.check.get('continued',False) for s in samples)
    result['physics/new_worlds']=sum('window_length' not in s.check for s in samples)
    return result
