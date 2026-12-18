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

# Use four reserved words in this isolated ABI. Leave soft widths, margins, and FB scaling intact.
fields=d/'src/enjade/common/fields.py'
st=fields.read_text()
for i in [15,16,17,21]:assert (' = '+str(i)+'\n') not in st.split('class ShapeField:')[0]
fields.write_text(st.replace('    fb_inverse = 14','    fb_inverse = 14\n    cubic_cloth = 15\n    cubic_sphere = 16\n    sphere_start = 17\n    cubic_ground = 21'))
new=new.replace('form, soft_width, inv_scale=0.01):','form, soft_width, inv_scale=0.01, cubic_a=500000.0):').replace('predictor=None, inv_scale=0.01):\n    incoming','predictor=None, inv_scale=0.01, cubic_a=500000.0):\n    incoming').replace('abs(form), soft_width, inv_scale)','abs(form), soft_width, inv_scale, cubic_a)').replace('a = cutlass.Float32(500000.0)','a = cutlass.Float32(cubic_a)')
assert new.count('cubic_a')==4
mesh=d/'src/enjade/contact/contact_area.py'
t=mesh.read_text()
t=t.replace('tangent_compliance, width, predictor, inv_scale):','tangent_compliance, width, predictor, inv_scale, cubic_a):').replace('tangent_compliance, hessian, width, predictor, inv_scale','tangent_compliance, hessian, width, predictor, inv_scale, cubic_a')
t=t.replace('                _evaluate_response_values(','''                first_sphere = cutlass.Int32(arg_integration_integers[world, Field.sphere_start])
                cubic_a = cutlass.Int32(arg_integration_integers[world, Field.cubic_cloth]).bitcast(cutlass.Float32)
                for corner in cutlass.range_constexpr(4):
                    if ids[corner] >= first_sphere and weights[corner] != 0:
                        cubic_a = cutlass.Int32(arg_integration_integers[world, Field.cubic_sphere]).bitcast(cutlass.Float32)
                for corner in cutlass.range_constexpr(4):
                    if ids[corner] >= first_sphere + 2562 and weights[corner] != 0:
                        cubic_a = cutlass.Int32(arg_integration_integers[world, Field.cubic_ground]).bitcast(cutlass.Float32)
                if first_sphere <= 0:
                    cubic_a = cutlass.Float32(500000.0)
                _evaluate_response_values(''').replace('raw, contact_response.fb_inverse(arg_integration_integers, world))','raw, contact_response.fb_inverse(arg_integration_integers, world), cubic_a)')
assert t.count('cubic_a')==7,t.count('cubic_a')
mesh.write_text(t)

p.write_text(new)
Path('normal.patch').write_text(''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True),fromfile='a/src/enjade/contact/response.py',tofile='b/src/enjade/contact/response.py')))
targets=['contact_contact_area','contact_recovery','solver_vertex_kernels','assembly_bsr_runtime']
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(tool.build,targets))
tool.finish()
hashes={}
for target in targets:
 name=Path('build/native/artifacts')/(target+'.so')
 hashes[target]=[hashlib.sha256((root/name).read_bytes()).hexdigest() for root in (old,d)]
 assert len(set(hashes[target]))==2,target
Path('artifacts.json').write_text(json.dumps(hashes,indent=2))
