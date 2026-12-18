import os,sys,shutil,subprocess
from pathlib import Path
base=Path(__file__).resolve().parent.parent
os.chdir(base)
for name in sys.argv[1:]:
 a=float((base/'stiffness'/f'{name}.txt').read_text())
 dest=base.parent/('cubic_stiff_'+name)
 dest.mkdir(exist_ok=True)
 (dest/'training').mkdir(exist_ok=True)
 for key in ['geom.npz','rollout']:
  if not (dest/key).is_symlink():(dest/key).symlink_to((base/key).readlink())
 for key in ['training/__init__.py','training/build_pair_contact.py','training/pair_contact.py','fb.py','arena.py','fixed_sampler.py','fixed_physics.py','triton_graph.py','yielding.py','evaluate.py','sphere.py','env.sh','run']:
  shutil.copyfile(key,dest/key)
 (dest/'build.py').write_text(Path('build.py').read_text().replace('500000.0',str(a)))
 print(name,a,flush=True)
 subprocess.run([sys.executable,'-u','build.py'],cwd=dest,env=dict(os.environ,ENJADE_ROOT=str(Path.home()/'Documents/enjade')),check=True)
