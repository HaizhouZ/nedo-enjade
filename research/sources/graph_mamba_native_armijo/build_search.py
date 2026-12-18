import importlib.util,os,json,hashlib
from pathlib import Path
os.environ['ENJADE_ROOT']=str(Path.home()/'Documents/enjade')
spec=importlib.util.spec_from_file_location('build',Path('../../publish.W0lNkc/nedo/training/build_pair_contact.py').resolve())
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.dst=Path('enjade_runtime').resolve();m.native=m.dst/'build/native'
m.build('solver_soft_linesearch')
f=m.native/'artifacts/manifest.json';d=json.loads(f.read_text());file='solver_soft_linesearch.so';b=(f.parent/file).read_bytes()
for entry in d['kernels'].values():
 if entry['file']==file:entry.update(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
f.write_text(json.dumps(d,indent=2))
