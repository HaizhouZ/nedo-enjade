"""Bounded cache of GPU graph connectivity shared by independent material draws."""
from collections import OrderedDict
from triton_graph import SymmetricTritonGraph
import numpy as np
import torch
_cache=OrderedDict()
def graph(clip,n,b):
    faces=[];off=0
    for mesh,fixed,_ in clip.fixed:
        if not fixed:
            faces.append(np.asarray(mesh.faces,dtype=np.int64)+off)
            off+=len(mesh.vertices)
    assert off==n
    host=np.concatenate(faces)
    key=(torch.cuda.current_device(),n,b,host.tobytes())
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key],True
    f=torch.as_tensor(host,device='cuda')
    e=torch.cat([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    e=torch.unique(torch.cat([e,e.flip(1)]),dim=0)
    edges=e[e[:,0]<e[:,1]].T.contiguous()
    g=SymmetricTritonGraph.build(torch.cat([e+j*n for j in range(b)]).T,b*n)
    _cache[key]=(edges,g)
    if len(_cache)>16:_cache.popitem(last=False)
    return (edges,g),False
