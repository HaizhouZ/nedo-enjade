"""Build sibling jobs from the same private NeDO-enjade export."""
from pathlib import Path
import shutil,os,sys,subprocess
base=Path(__file__).resolve().parent
os.chdir(base)
def generate(tag):
 assert tag in ['fb_embedded','prox_embedded','direct_embedded']
 dest=base.parent/('cubic_pd_'+tag)
 dest.mkdir(exist_ok=True)
 assert not (dest/'train').exists()
 for name in ['eval','training']:(dest/name).mkdir(exist_ok=True)
 for name in ['geom.npz','rollout']:
  if not (dest/name).is_symlink():(dest/name).symlink_to((base/name).readlink())
 for name in ['fb.py','monitor.py','arena.py','fixed_sampler.py','fixed_physics.py','triton_graph.py','yielding.py','evaluate.py','sphere.py','relay.py','check.py','env.sh','run','cold.py','warm.py','start.sh','watch.sh','validate.sh','warm.sh','final.sh','score.py','loads.py','summarize.py','training/__init__.py','training/build_pair_contact.py','training/pair_contact.py']:
  shutil.copyfile(name,dest/name)
 watch=dest/'watch.sh'
 watch.write_text(watch.read_text().replace('for step in 050000', 'for step in 010000 050000'))
 final=dest/'final.sh'
 final.write_text(''.join(line for line in final.read_text().splitlines(keepends=True) if 'warm_old.json' not in line))
 law={'fb_embedded':'native FB','prox_embedded':'proximal cubic a=500000','direct_embedded':'direct cubic a=500000'}[tag]
 pf=dest/'fb.py'
 pf.write_text(pf.read_text().replace('proximal cubic normal a=500000 N/m^2 at native contact zero, radial FB friction',law+' normal at native contact zero, embedded official friction eps=0.01 m/s'))
 s=Path('build.py').read_text()
 pre=s[:s.index('p=d/')]
 finish=s[s.index('targets='):]
 patch=s[s.index('p=d/'):s.index('targets=')]
 if tag=='fb_embedded':patch=''
 if tag=='direct_embedded':patch=patch.replace('rho = cutlass.Float32(inv_scale) * compliance','rho = cutlass.Float32(0.)').replace('Use the native proximal','Direct evaluation with zero proximal')
 body=Path('modify.inc').read_text().replace('DIRECT = False','DIRECT = '+str(tag=='direct_embedded'))
 (dest/'embedded.inc').write_text(Path('embedded.inc').read_text())
 (dest/'build.py').write_text(pre+patch+body+finish)
 subprocess.run([sys.executable,'-u','build.py'],cwd=dest,env=dict(os.environ,ENJADE_ROOT=str(Path.home()/'Documents/enjade')),check=True)
for tag in sys.argv[1:]:
 print('build',tag,flush=True)
 generate(tag)
