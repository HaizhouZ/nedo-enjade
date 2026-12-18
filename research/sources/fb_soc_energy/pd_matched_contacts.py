"""Attribute the residual difference at identical trial positions by contact pair."""
import json
from pathlib import Path
import numpy as np

out=Path('primal_dual_500k')
with np.load(out/'matched_995_vectors.npz') as d:
    a,b='pcg_soc','native_pcg'
    residual=d[a+'_R']-d[b+'_R']
    assert np.array_equal(d[a+'_dx'],d[b+'_dx'])
    assert np.array_equal(d[a+'_bulk'],d[b+'_bulk'])
    def by_key(branch):
        keys=d[branch+'_keys']
        idx=np.lexsort(keys.T)
        return [keys[idx]]+[d[branch+'_'+field][idx] for field in ('witness','lambda','normal')]
    keys,w,l1,n1=by_key(a)
    keys0,w0,l0,n0=by_key(b)
    assert np.array_equal(keys,keys0) and np.array_equal(w,w0) and np.array_equal(n1,n0)
    ids=w[:,:4].copy()
    weights=w[:,4:].copy().view(np.float32)
    valid=(ids>=0)&(weights!=0)
    lay=ids//2601
    lo=np.where(valid,lay,99).min(1)
    hi=np.where(valid,ids,-1).max(1)
    delta=l1-l0
    normal=n1.astype(float)
    norm=np.linalg.norm(normal,axis=1,keepdims=True)
    normal/=np.maximum(norm,1e-30)
    normal_delta=(delta*normal).sum(1,keepdims=True)*normal
    total=np.zeros_like(residual)
    results={}
    for label,group in {'intralayer':(hi<13005)&(hi//2601==lo),'interlayer':(hi<13005)&(hi//2601!=lo),
            'sphere':(hi>=13005)&(hi<15567),'floor':hi>=15567}.items():
        mask=valid & (ids<13005) & group[:,None]
        for component,lam in [('normal',normal_delta),('tangent',delta-normal_delta)]:
            vec=np.zeros_like(residual)
            np.add.at(vec,ids[mask],(weights[:,:,None]*lam[:,None])[mask])
            total+=vec
            results[label+'_'+component]=float((vec*residual).sum()/(residual**2).sum())
    assert np.allclose(total,residual,atol=2e-6)
    print(results)
    (out/'matched_995_contact_shares.json').write_text(json.dumps(results,indent=2))
