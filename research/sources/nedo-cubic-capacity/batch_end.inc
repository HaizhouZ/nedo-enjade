def record(e):
    a=e.solver.dat
    snapshot=e.state.collision_snapshot
    pairs=snapshot.contacts
    item=Packet()
    item.gamma=a.gamma
    item.radius=a.radius
    item.reference=from_torch(snapshot.reference,dtype=wp.vec3)
    item.x=item.reference
    item.y=item.reference
    item.z=item.reference
    item.points=from_torch(e.state.body_contact.collision_points,dtype=wp.vec3)
    item.normals=from_torch(e.state.body_contact.collision_normals,dtype=wp.vec3)
    item.displacement=a._disp_wp
    item.vert_bounds=a._vert_bounds_wp
    item.face_bounds=a._face_bounds_wp
    item.edge_bounds=a._edge_bounds_wp
    item.fractions=a._fractions_wp
    item.faces=a._faces_wp
    item.edges=a._edges_wp
    for name in ('vertex_ids','face_ids','edge_a','edge_b'):
        setattr(item,name,from_torch(getattr(pairs,name),dtype=wp.int32))
    shape=max(len(a._faces_i32),len(a._edges_i32)),len(pairs.vertex_ids),len(pairs.edge_a)
    return snapshot,item,item.__ctype__(),shape

_buffer=None
@torch.no_grad()
def limit(group,sizes,candidate,proposal):
    from ..train.batch import _patch_vec3_1d
    global _buffer
    if _buffer is None:_buffer=PacketBuffer()
    assert candidate.is_contiguous() and proposal.is_contiguous()
    trial=torch.empty_like(candidate)
    x,y,z=candidate.data_ptr(),proposal.data_ptr(),trial.data_ptr()
    packets=[];off=0;n=len(group);count=max(sizes)
    bounds=verts=edges=0
    for e,size in zip(group,sizes):
        cache=e._cache
        if not hasattr(cache,'dat_rec') or cache.dat_rec[0] is not e.state.collision_snapshot:
            cache.dat_rec=record(e)
        _,_,p,(nb,nv,ne)=cache.dat_rec
        _patch_vec3_1d(p.x,x+off,size)
        _patch_vec3_1d(p.y,y+off,size)
        _patch_vec3_1d(p.z,z+off,size)
        packets.append(p)
        bounds=max(bounds,nb);verts=max(verts,nv);edges=max(edges,ne)
        off+=size*12
    with wp.ScopedStream(warp_stream(candidate.device),sync_enter=False,sync_exit=False):
        buf=_buffer.upload(candidate.device,packets)
        for fn,limit_n in ((start,count),(build,bounds),(vt,verts),(ee,edges),(finish,count)):
            if limit_n: wp.launch(fn,dim=(n,limit_n),inputs=[buf])
    move=proposal-candidate
    norm=move.square().sum(1,keepdim=True)
    gain=torch.where(norm>1e-18,((trial-candidate)*move).sum(1,keepdim=True)/norm.clamp_min(1e-30),1.).clamp(0.,1.)
    return trial,gain
