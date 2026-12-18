from pathlib import Path
import shutil,os
base=Path(__file__).resolve().parent
for name,template in [('cubic_al','cubic_primal_dual'),('cubic_al_embedded','cubic_pd_prox_embedded'),('cubic_al_control_fb','cubic_pd_fb_embedded')]:
 d=base.parent/name
 t=base.parent/template
 assert not (d/'train').exists()
 for folder in ['eval','training']:(d/folder).mkdir(exist_ok=True,parents=True)
 for file in 'fb.py arena.py fixed_sampler.py fixed_physics.py triton_graph.py yielding.py evaluate.py sphere.py relay.py check.py env.sh run cold.py warm.py start.sh watch.sh validate.sh warm.sh final.sh score.py loads.py training/__init__.py training/build_pair_contact.py training/pair_contact.py embedded.inc'.split():shutil.copyfile(t/file,d/file)
 for file in ['geom.npz','rollout']:
  if not (d/file).is_symlink():(d/file).symlink_to((t/file).readlink())
 if 'control' in name:
  for file in ['contact.patch','artifacts.json','build.py','test_embedded.py']:shutil.copyfile(t/file,d/file)
  shutil.copytree(t/'.enjade-training',d/'.enjade-training',dirs_exist_ok=True,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','generated'))
 elif name!=base.name:
  shutil.copyfile(base/'build.py',d/'build.py')
  shutil.copyfile(t/'test_embedded.py',d/'test_embedded.py')
 f=d/'fb.py';s=f.read_text().replace("d=next(Path('../..').glob('publish.*/dataset')).resolve()", "d=Path(os.environ['NEDO_DATASET']) if 'NEDO_DATASET' in os.environ else next(Path('../..').glob('publish.*/dataset')).resolve()")
 if 'control' not in name:
  a=s.index("physics='enjade primal-dual")
  b=s.index(",gradient=",a)
  s=s[:a]+"physics='cubic AL normal a=500000 N/m^2, exact shifted recovery at trial, "+("embedded friction" if 'embedded' in name else "radial FB friction")+", hybrid DAT'"+s[b:]
 f.write_text(s)
 f=d/'watch.sh';f.write_text(f.read_text().replace('for step in 050000','for step in 010000 050000'))
 f=d/'final.sh';f.write_text(''.join(l for l in f.read_text().splitlines(True) if 'warm_old' not in l and 'summarize.py' not in l))
