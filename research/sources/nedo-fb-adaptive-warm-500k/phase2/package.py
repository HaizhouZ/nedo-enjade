from pathlib import Path
import difflib,zipfile
D=Path(__file__).resolve().parent
root=D.parent
assert root==Path.cwd()
for before,path in [('phase2/base','phase2/current.patch'),('speed/base','phase2/both.patch')]:
    patch=[]
    for p in sorted(Path('code').glob('*.py')):
        prev=Path(before,p.name)
        old=prev.read_text().splitlines(True) if prev.exists() else []
        patch.extend(difflib.unified_diff(old,p.read_text().splitlines(True),
                  fromfile='a/'+str(p) if prev.exists() else '/dev/null',tofile='b/'+str(p)))
    Path(path).write_text(''.join(patch))
files=['phase2/'+name for name in ('README.md','both.patch','current.patch','cycles.csv','partial.csv','cycles.py','verify.log','verify.py','natural.log','trans.log','observe.py','obstacle.json')]
files+=['speed/'+name for name in ('audit.py','audit.log','a2.log','matched.csv','trans.log')]
files+=['code/'+name+'.py' for name in ('fb','fixed_sampler','transition_graph','row_layout','train','soc_backend','check_transitions','check_natural')]
files+=['phase2/base/fixed_sampler.py']
with zipfile.ZipFile(D/'training_speed_v2.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in files:
        if Path(name).exists():z.write(name)
    z.write(root.parents[1]/'publish.W0lNkc/nedo/training/triton_layer_norm.py','training/triton_layer_norm.py')
