from pathlib import Path
import numpy as np,json,time,math,sys,os
def show():
 rows=[json.loads(s) for s in open('train/train.jsonl') if s.endswith('\n')]
 r=rows[-1]; step=r['step']; t=r['seconds']
 w=rows[-100:]
 logs=sorted(Path('eval').glob('report_*.json'))
 spin=sorted(Path('eval').glob('warm_*.json'))
 print(f"{step:,} updates, {t:.1f}s, {step/t:.1f}/s, ETA {(500000-step)/step*t/60:.1f} min, recent accepted {np.mean([u['accepted_fraction'] for u in w]):.5f}, max allocated {max(u['memory_gib'] for u in rows):.2f} GiB, snapshots {len(list(Path('train').glob('weights_*.pt')))}, source {r['source']}")
 if logs:
  k=json.loads(logs[-1].read_text())
  print('validation',k['step'],k['complete'],*[round(k.get(key,0)*1000,3) for key in ['applied_rms_N_5','applied_rms_N_15','applied_rms_N_15_p90']])
 if spin:print('spin',spin[-1].read_text().replace('\n',' ')[:200])
 if not all(math.isfinite(u['grad_norm']) for u in w):print('warning: nonfinite gradient')
 if Path('exit_code').exists():print('exit',Path('exit_code').read_text())
if __name__=='__main__':
 if len(sys.argv)>1:
  goal=int(sys.argv[1]);deadline=time.monotonic()+float(sys.argv[2])
  while time.monotonic()<deadline and not Path('exit_code').exists():
   rows=Path('train/train.jsonl').read_text().strip().splitlines()
   try:r=json.loads(rows[-1])
   except ValueError:time.sleep(1);continue
   if r['step']>=goal or not math.isfinite(r['grad_norm']) or r['accepted_fraction']<.5:break
   time.sleep(3)
 show()
