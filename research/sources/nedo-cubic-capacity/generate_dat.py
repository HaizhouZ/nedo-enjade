from pathlib import Path
root=Path('hard_src/nedo')
s=(root/'collision/dat.py').read_text()
b=(root/'train/batch.py').read_text()
def kernel(name,fields,contents):
 args=''.join(f'    {k}=packet.{k}\n' for k in fields.split())
 return f"""
@wp.kernel(module="unique",module_options={{"enable_backward":False,"fuse_fp":{name!='finish'}}})
def {name}(items: wp.array[Packet]):
    row,idx=wp.tid()
    packet=items[row]
    origin=packet.x
{args}{contents}
"""
out=s[:s.index('from dataclasses')]+Path('batch_dat.inc').read_text()
out+=kernel('build','displacement faces edges face_bounds edge_bounds',s.split('    idx = wp.tid()\n')[1].split('@wp.kernel')[0])
for name,fields in [('vt','vert_bounds face_bounds faces vertex_ids face_ids'),('ee','edge_bounds edges edge_a edge_b')]:
 code=s.split('def _'+name+'_truncate(')[1].split('@wp.kernel')[0]
 body=code.split('    for pair in range(wp.tid(), count, stride):\n')[1].replace('continue','return')
 out+=kernel(name,fields+' displacement fractions gamma',f"    pair=idx\n    if pair<{fields.split()[-1]}.shape[0]:\n"+body)
apply=s.split('    point = current[i]')[1].split('    if budget <')[0]
out+=kernel('finish','reference displacement fractions radius',"""    i=idx
    if i>=origin.shape[0]:
        return
    current=origin
    positions=packet.z
    point = current[i]"""+apply)
out+=b[b.index('class _TrajectoryBatchBuffer'):b.index('_TRAJECTORY_BUFFER =')].replace('_TrajectoryBatchBuffer','PacketBuffer').replace('EnergyTrajectory','Packet')
out+=Path('batch_end.inc').read_text()
(root/'collision/batch_dat.py').write_text(out)
