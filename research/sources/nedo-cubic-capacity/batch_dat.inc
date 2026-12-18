import warp as wp
import torch
from ..warp_utils import from_torch,warp_stream
from .dat import _clip_vertex, _expand_box, _aabbs_separated
from .separators import vt_division_plane, ee_division_plane
wp.set_module_options({"enable_backward":False})

@wp.struct
class Packet:
    x: wp.array[wp.vec3]
    y: wp.array[wp.vec3]
    z: wp.array[wp.vec3]
    reference: wp.array[wp.vec3]
    points: wp.array2d[wp.vec3]
    normals: wp.array2d[wp.vec3]
    displacement: wp.array[wp.vec3]
    vert_bounds: wp.array2d[wp.vec3]
    face_bounds: wp.array2d[wp.vec3]
    edge_bounds: wp.array2d[wp.vec3]
    fractions: wp.array[float]
    faces: wp.array2d[wp.int32]
    edges: wp.array2d[wp.int32]
    vertex_ids: wp.array[wp.int32]
    face_ids: wp.array[wp.int32]
    edge_a: wp.array[wp.int32]
    edge_b: wp.array[wp.int32]
    gamma: float
    radius: float

@wp.kernel(module_options={"enable_backward":False,"fuse_fp":False},module="unique")
def start(items: wp.array[Packet]):
    row,i=wp.tid()
    a=items[row]
    if i>=a.x.shape[0]:
        return
    p=a.x[i]
    step=a.y[i]-p
    n=a.normals[i,0]
    gap=wp.dot(p-a.points[i,0],n)
    closing=-wp.dot(step,n)
    t=float(1.0)
    if closing>0.0:
        t=wp.min(1.0,0.9*wp.max(0.0,gap-1.e-6)/closing)
    d=(p+t*step)-p
    a.displacement[i]=d
    lo,hi=_expand_box(p,p,wp.length(d))
    a.vert_bounds[i,0]=lo
    a.vert_bounds[i,1]=hi
    a.fractions[i]=1.0
