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
before='normal_complementarity(-depth + shift, old, compliance, form == 2, row, inv_scale)'
assert s.count(before)==1
new=s.replace(before,before.replace("form == 2","form == 1"))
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
