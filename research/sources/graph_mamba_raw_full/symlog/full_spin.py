from pathlib import Path
import sys,os,runpy
import arms,torch
root=Path(__file__).resolve().parent
arm=sys.argv[1];seed=int(sys.argv[2]);step=int(sys.argv[3])
dest=root/'full'/sys.argv[4]
ck=torch.load(dest/f'weights_{step:06d}.pt',map_location='cpu',weights_only=True)
assert ck['arm']==arm and ck['symlog_ref']==arms.ref
arms.configure(arm)
src=(root.parent/'run/rotation').resolve()
rot=dest/'rotation'
rot.mkdir(exist_ok=True)
for f in ['full.npz','geom.npz','settled.npz']:
    if not (rot/f).exists():(rot/f).symlink_to(src/f)
sys.path.insert(0,str(src))
os.chdir(rot)
sys.argv=['eval.py',str(step),'15','8','1800']
runpy.run_path(str(src/'eval.py'),run_name='__main__')
