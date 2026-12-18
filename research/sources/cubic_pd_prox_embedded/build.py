from pathlib import Path
import shutil,os,difflib,concurrent.futures,hashlib,json
from training import build_pair_contact as tool
d=tool.dst
old=Path.home()/'Documents/nedo/.enjade-training'
assert d.resolve()!=old.resolve()
(d/'ready').unlink(missing_ok=True)
for sub in ('build','src'):
 shutil.copytree(old/sub,d/sub,dirs_exist_ok=True,symlinks=True,ignore=shutil.ignore_patterns('__pycache__'))
if not (d/'pyproject.toml').exists():(d/'pyproject.toml').symlink_to(old/'pyproject.toml')
p=d/'src/enjade/contact/response.py'
s=p.read_text()
a=s.index('    normal_force =',s.index('def normal_response('))
b=s.index('    return normal_force, normal_stiffness',a)
new=s[:a]+'''    # Cubic potential a*max(depth,0)^3/3. Use the native proximal
    # compliance rho, with old the incoming compressive multiplier.
    # sqrt(fn/a) + rho*(fn-old) = depth on the loaded branch.
    normal_force = cutlass.Float32(0.0)
    normal_stiffness = cutlass.Float32(0.0)
    if compliance > 0:
        rho = cutlass.Float32(inv_scale) * compliance
        u = max(depth + rho * old, cutlass.Float32(0.0))
        a = cutlass.Float32(500000.0)
        y = 2.0 * u / (1.0 + cute.math.sqrt(1.0 + 4.0 * rho * a * u))
        normal_force = a * y * y
        normal_stiffness = 2.0 * a * y / (1.0 + 2.0 * rho * a * y)
'''+s[b:]
p.write_text(new)
Path('normal.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='a/src/enjade/contact/response.py',tofile='b/src/enjade/contact/response.py')))
DIRECT = False
p=d/'src/enjade/contact/response.py'
s=p.read_text()
idx=s.index('@cute.jit\ndef projected_force(')
s=s[:idx]+Path('embedded.inc').read_text()+s[idx:]
a=s.index('    radial_tangent_response(',s.index('def projected_force('))
b=s.index('    for k in cutlass.range_constexpr(3):',a)
s=s[:a]+'    embedded_tangent(normal, slip, friction, fn, tf, h)\n'+s[b:]
p.write_text(s)
r=d/'src/enjade/contact/recovery.py'
s=r.read_text()
def replace(x,y):
 global s
 assert s.count(x)==1,x
 s=s.replace(x,y)
replace('from enjade.contact.response import fb_inverse', 'from enjade.contact.response import embedded_writeback, fb_inverse')
replace('delta, force, normal, point, material, step = local_arrays(6)','delta, force, normal, point, material, step, witness, slip = local_arrays(8)')
replace('                delta[k] = 0.0','                delta[k] = 0.0\n                witness[k] = 0.0')
replace('                    delta.store(delta.load() + step.load() * weight)','''                    delta.store(delta.load() + step.load() * weight)
                    witness.store(witness.load() + point.load() * weight)''')
mesh_load='max(dot(normal, force), 0.0)'
if DIRECT:
 mesh_load='500000.0 * max(history_data[w, 15, slot] - dot(normal, witness), 0.0)**2 * history_state[w, slot, 7]'
replace('            project_recovered_force(normal, history_data[w, 12, slot], force, frozen)','''            witness.store(witness.load() + delta.load())
            for k in cutlass.range_constexpr(3):
                slip[k] = witness[k] - history_data[w, k, slot]
            embedded_writeback(normal, slip, history_data[w, 12, slot], '''+mesh_load+''', force)''')
plane_load='max(dot(normal, force), 0.0)'
if DIRECT:plane_load='500000.0 * max(depth - nd, 0.0)**2'
replace('                project_recovered_force(normal, mu, force, frozen)','''                slip.store(slip.load() + step.load())
                embedded_writeback(normal, slip, mu, '''+plane_load+''', force)''')
r.write_text(s)
with open('contact.patch','w') as patch:
 for file in [p,r]:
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
