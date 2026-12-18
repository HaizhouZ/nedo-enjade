import json,sys,statistics
from pathlib import Path
for d in sys.argv[1:]:
 for p in ([Path(d)] if d.endswith('.json') else sorted(Path(d).glob('hz*.json'),key=lambda f:-int(f.stem[2:]))):
  r=json.loads(p.read_text())['records']
  a=[x.get('force_rms_N') for x in r if x['outer']==15 or not x['valid']]
  print(p, " ".join(f"{x:.4g}" if x is not None else "fail" for x in a))
