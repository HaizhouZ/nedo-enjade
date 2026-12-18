"""Re-evaluate the 500k MinMap model, changing only the contact scale."""
import sys,runpy
from pathlib import Path
from functools import partial
from training.pair_contact import activate
activate()
import training.scan_clothtransformer_collision as sc
from enjade.common.fields import Field
import torch
root=Path(__file__).resolve().parent.parent
level=int(sys.argv[1]); mode=sys.argv[2]
assert 0<level<100
dest=root/'scales'/'low'/'repeat'
sc.ContactSettings=partial(sc.ContactSettings,fb_scale=float(level))
if mode=='pcg':
 base_sim=sc.Simulation
 def synced(*args,**kw):
  sim=base_sim(*args,**kw)
  torch.cuda.synchronize()
  print('pcg header',torch.from_dlpack(sim._solvers[0].integration.integers)[0,Field.contact_normal_form].item(),flush=True)
  return sim
 sc.Simulation=synced
orig=sc.Probe.__init__
def checked(self,*a,**kw):
 orig(self,*a,**kw)
 x=torch.from_dlpack(self.owner.integration.integers)[0]
 inv=x[Field.fb_inverse].view(torch.float32).item()
 print('MinMap',int(x[Field.contact_normal_form]),'fb_scale',1/inv,flush=True)
 assert int(x[Field.contact_normal_form])==-1 and abs(inv*level-1)<1.e-6
sc.Probe.__init__=checked
entry={'steps':'scales/steps.py','branch':'scales/branch.py','long':'long_test.py','pcg':'pcg_spin.py','reference':'pcg_cold.py','fifty':'cold50.py'}[mode]
path=root/entry
src=path.read_text()
sys.argv=[str(path),{'steps':'M','branch':'M','long':'500000','pcg':f'minmap_s{level}_15x20_settled','reference':'20','fifty':'500000'}[mode]]
if mode=='pcg':sys.argv+=['15','20','1800']
if mode in ['steps','branch']:
 src=src.replace(mode.replace('steps','detail')+'_{tag}.csv',f'low/{mode}_{level}.csv')
elif mode in ['long','reference','fifty']:
 src=src.replace("here/'eval'",repr(dest.as_posix())).replace("Path(__file__).resolve().parent/'eval'",repr(dest.as_posix()))
 src=src.replace('dest=' +repr(dest.as_posix()),'dest=Path('+repr(dest.as_posix())+')')
 src=src.replace('_{tag}.',f'_s{level}'+'.').replace("f'train/weights_s"+str(level)+".pt'","f'train/weights_{tag}.pt'")
 assert "dest=Path("+repr(dest.as_posix())+")" in src
exec(compile(src,str(path),'exec'),dict(__name__='__main__',__file__=str(path)))
