"""Build the isolated cubic multiplier response for mesh and plane, both friction variants."""
from pathlib import Path
import subprocess,os,sys,concurrent.futures,shutil,difflib,hashlib,json
from training import build_pair_contact as tool
d=tool.dst
old=Path.home()/'Documents/nedo/.enjade-training'
embedded=Path.cwd().name=='cubic_al_embedded_high'
assert d.resolve()!=old.resolve() and Path.cwd().name in ['cubic_al_high','cubic_al_embedded_high']
assert not Path('train').exists()
(d/'ready').unlink(missing_ok=True)
for sub in ['build','src']:
 shutil.copytree(old/sub,d/sub,dirs_exist_ok=True,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
if not (d/'pyproject.toml').exists():(d/'pyproject.toml').symlink_to(old/'pyproject.toml')
p=d/'src/enjade/contact/response.py'
s=p.read_text()
a=s.index('@cute.jit\ndef normal_response(')
b=s.index('@cute.jit\ndef projected_force(',a)
s=s[:a]+'''@cute.jit
def cubic_al(depth, old):
    a = cutlass.Float32(500000.0)
    u = max(depth + cute.math.sqrt(max(old, cutlass.Float32(0.0)) / a), cutlass.Float32(0.0))
    return a * u * u, 2.0 * a * u


@cute.jit
def normal_response(depth, old, compliance, form, soft_width, inv_scale=0.01):
    f = cutlass.Float32(0.0)
    k = cutlass.Float32(0.0)
    if compliance > 0:
        f, k = cubic_al(depth, old)
    return f, k


'''+(Path('embedded.inc').read_text() if embedded else '')+s[b:]
if embedded:
 a=s.index('    radial_tangent_response(',s.index('def projected_force('))
 b=s.index('    for k in cutlass.range_constexpr(3):',a)
 s=s[:a]+'    embedded_tangent(normal, slip, friction, fn, tf, h)\n'+s[b:]
p.write_text(s)
r=d/'src/enjade/contact/recovery.py'
s=r.read_text()
def edit(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
edit('from enjade.contact.response import fb_inverse','from enjade.contact.response import cubic_al, fb_inverse')
edit('delta, force, normal, point, material, step = local_arrays(6)','delta, force, normal, point, material, step, witness, slip, prior = local_arrays(9)')
edit('                delta[k] = 0.0','''                delta[k] = 0.0
                witness[k] = 0.0
                prior[k] = history_state[w, slot, k]''')
edit('                    delta.store(delta.load() + step.load() * weight)','''                    delta.store(delta.load() + step.load() * weight)
                    witness.store(witness.load() + point.load() * weight)''')
edit('            if cute.size(predictor, mode=[1]) == 8:', '''            # Re-evaluate the shifted cubic at the full trial, once from the incoming multiplier.
            witness.store(witness.load() + delta.load())
            al_depth = history_data[w, 15, slot] - dot(normal, witness)
            al_force, al_slope = cubic_al(al_depth, dot(normal, prior))
            al_force *= history_state[w, slot, 7]
            if integers[w, Field.contact_area_enabled] != 0:
                al_force *= area_weight[w, slot]
            correction = al_force - dot(normal, force)
            for k in cutlass.range_constexpr(3):
                force[k] += normal[k] * correction
            if cute.size(predictor, mode=[1]) == 8:''')
edit('                if cute.size(plane_state, mode=[2]) == 12:', '''                al_force, al_slope = normal_response(depth - nd, dot(normal, lam), area * plane_compliance[p, v, w], 0, 0.0)
                correction = al_force - dot(normal, force)
                for k in cutlass.range_constexpr(3):
                    force[k] += normal[k] * correction
                if cute.size(plane_state, mode=[2]) == 12:''')
edit('import cubic_al, fb_inverse','import cubic_al, normal_response, fb_inverse')
if embedded:
 edit('import cubic_al, normal_response','import embedded_writeback, cubic_al, normal_response')
 edit('            project_recovered_force(normal, history_data[w, 12, slot], force, frozen)','''            for k in cutlass.range_constexpr(3):
                slip[k] = witness[k] - history_data[w, k, slot]
            embedded_writeback(normal, slip, history_data[w, 12, slot], al_force, force)''')
 edit('                project_recovered_force(normal, mu, force, frozen)','''                slip.store(slip.load() + step.load())
                embedded_writeback(normal, slip, mu, al_force, force)''')
r.write_text(s)
fields=d/'src/enjade/common/fields.py'
t=fields.read_text()
assert ' = 15\n' not in t.split('class ShapeField:')[0]
fields.write_text(t.replace('    fb_inverse = 14','    fb_inverse = 14\n    al_a = 15'))
s=p.read_text()
s=s.replace('def cubic_al(depth, old):\n    a = cutlass.Float32(500000.0)', '''def al_coefficient(integers, world):
    a = cutlass.Int32(integers[world, Field.al_a]).bitcast(cutlass.Float32)
    return a if a > 0.0 else cutlass.Float32(500000.0)


@cute.jit
def cubic_al(depth, old, a):''')
s=s.replace('form, soft_width, inv_scale=0.01):','form, soft_width, inv_scale=0.01, cubic_a=500000.0):').replace('f, k = cubic_al(depth, old)','f, k = cubic_al(depth, old, cubic_a)')
s=s.replace('predictor=None, inv_scale=0.01):\n    incoming','predictor=None, inv_scale=0.01, cubic_a=500000.0):\n    incoming').replace('abs(form), soft_width, inv_scale)','abs(form), soft_width, inv_scale, cubic_a)')
assert s.count('cubic_a=')==2
p.write_text(s)
mesh=d/'src/enjade/contact/contact_area.py'
s=mesh.read_text().replace('tangent_compliance, width, predictor, inv_scale):','tangent_compliance, width, predictor, inv_scale, cubic_a):').replace('tangent_compliance, hessian, width, predictor, inv_scale','tangent_compliance, hessian, width, predictor, inv_scale, cubic_a')
s=s.replace('raw, contact_response.fb_inverse(arg_integration_integers, world))','raw, contact_response.fb_inverse(arg_integration_integers, world), contact_response.al_coefficient(arg_integration_integers, world))')
assert s.count('al_coefficient(')==1
mesh.write_text(s)
bsr=d/'src/enjade/assembly/bsr/runtime.py'
s=bsr.read_text().replace('from enjade.contact.response import ', 'from enjade.contact.response import al_coefficient\nfrom enjade.contact.response import ',1).replace('plane_predictor(plane_state, plane, vertex, 0), fb_inverse(integers, 0),','plane_predictor(plane_state, plane, vertex, 0), fb_inverse(integers, 0), al_coefficient(integers, 0),')
assert s.count('al_coefficient')==2
bsr.write_text(s)
s=r.read_text().replace('import cubic_al, normal_response','import al_coefficient, cubic_al, normal_response').replace('embedded_writeback, cubic_al, normal_response','embedded_writeback, al_coefficient, cubic_al, normal_response').replace('cubic_al(al_depth, dot(normal, prior))','cubic_al(al_depth, dot(normal, prior), al_coefficient(integers,w))').replace('plane_predictor(plane_state, p, v, w), fb_inverse(integers, w))','plane_predictor(plane_state, p, v, w), fb_inverse(integers, w), al_coefficient(integers,w))').replace('area * plane_compliance[p, v, w], 0, 0.0)','area * plane_compliance[p, v, w], 0, 0.0, 0.01, al_coefficient(integers,w))')
assert s.count('al_coefficient')==4
r.write_text(s)

with open('contact.patch','w') as patch:
 for file in [p,r,mesh,bsr,fields]:
  rel=str(file.relative_to(d))
  patch.writelines(difflib.unified_diff((old/rel).read_text().splitlines(True),file.read_text().splitlines(True),fromfile='a/'+rel,tofile='b/'+rel))
targets=['contact_contact_area','contact_recovery','solver_vertex_kernels','assembly_bsr_runtime']
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(tool.build,targets))
tool.finish()
hashes={}
for target in targets:
 name=Path('build/native/artifacts')/(target+'.so')
 hashes[target]=[hashlib.sha256((root/name).read_bytes()).hexdigest() for root in (old,d)]
 assert len(set(hashes[target]))==2,target
Path('artifacts.json').write_text(json.dumps(hashes,indent=2))
