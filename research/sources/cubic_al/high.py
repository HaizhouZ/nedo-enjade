from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
for tag in ('cubic_al','cubic_al_embedded'):
 src=root.parent/tag
 d=root.parent/(tag+'_high')
 assert not (d/'train').exists()
 for folder in ['eval','training']:(d/folder).mkdir(exist_ok=True,parents=True)
 for f in [*src.glob('*.py'),*src.glob('*.sh'),src/'run',src/'embedded.inc',*src.glob('training/*.py')]:
  if f.name not in ('create.py','high.py','summary_al.py','summary_al.sh','send.sh','sync_al.sh','watch_all.sh','remote.sh','kprobe_gen.py'):
   shutil.copyfile(f,d/f.relative_to(src))
 for name in ('geom.npz','rollout'):
  if not (d/name).is_symlink():(d/name).symlink_to((src/name).readlink())
 for name in ('kprobe.py','extended.py'):shutil.copyfile(root/name,d/name)
 s=(root/'build.py').read_text().replace("'cubic_al_embedded'","'cubic_al_embedded_high'").replace("['cubic_al',","['cubic_al_high',")
 s=s.replace("with open('contact.patch'",(root/'high_patch.inc').read_text()+"\nwith open('contact.patch'").replace('for file in [p,r]:','for file in [p,r,mesh,bsr,fields]:')
 (d/'build.py').write_text(s)
