"""Reuse the old continuous native-search harness. Store only trial statistics locally."""
from pathlib import Path
import sys,os,contextlib
import fb
from tune import calibrated
src=Path('sweep400_500/dist/continuous.py').read_text()
cfg=sys.argv[1];ck=sys.argv[2] if len(sys.argv)>2 else '500000'
destdir=Path(os.environ['OUT'])/'long'/cfg
destdir.mkdir(exist_ok=True,parents=True)
src=src.replace(' dest=Path(__file__).parent',' dest=destdir')
src=src.replace(" np.save(dest/(tag+'_continuous.npy'),nodes.cpu().numpy())",'')
i='  s=AcceptedSample('
assert src.count(i)==1
src=src.replace(i,'  stack.enter_context(calibrated(net,cfgname))\n'+i)
sys.argv=[sys.argv[0],ck,'15','8','1200']
cfgname=cfg
with contextlib.ExitStack() as stack:exec(compile(src,'official-replay','exec'))
