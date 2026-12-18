"""Record the calibrated trajectory with the exact same contact operator as in capture.py."""
from pathlib import Path
import os,sys,contextlib
import fb
from tune import calibrated
base=Path(os.environ['OUT'])
setting_name=sys.argv[1]
s=(base/'capture.py').read_text().replace('s=s.replace(\'  state.search=NativeSearch', '''s=s.replace("  state=fb.WorldBatch","  scope.enter_context(calibrated(net,setting_name))\\n  state=fb.WorldBatch")
s=s.replace('  state.search=NativeSearch''').replace("f'seed_{j}.pt'", "f'{setting_name}_seed_{j}.pt'").replace('captured805.csv',setting_name+'_captured805.csv')
with contextlib.ExitStack() as scope:exec(compile(s,'measure-805','exec'))
a=(base/'audit.py').read_text().replace('    traces=[];pert=[]','    scope.enter_context(calibrated(net,setting_name))\n    traces=[];pert=[]').replace("f'seed_{k}.pt'","f'{setting_name}_seed_{k}.pt'").replace('signal.csv',setting_name+'_signal.csv').replace('perturb.csv',setting_name+'_perturb.csv')
# Input derivatives in the modified normalization include the common denominator.
a=a.replace('input_slope=1-(f[j]/10)**2','tanh_slope=1-(f[j]/10)**2')
with contextlib.ExitStack() as scope:exec(compile(a,'audit-805','exec'))
