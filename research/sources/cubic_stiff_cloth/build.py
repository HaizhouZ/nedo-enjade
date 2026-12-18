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
        a = cutlass.Float32(9318470.0)
        y = 2.0 * u / (1.0 + cute.math.sqrt(1.0 + 4.0 * rho * a * u))
        normal_force = a * y * y
        normal_stiffness = 2.0 * a * y / (1.0 + 2.0 * rho * a * y)
'''+s[b:]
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
