from pathlib import Path
import time,statistics as st,json,os
base=Path(__file__).resolve().parent
jobs=['cubic_primal_dual','cubic_pd_fb_embedded','cubic_pd_prox_embedded','cubic_pd_direct_embedded']
for d in jobs:
 a=base.parent/d
 log=a/'train/train.jsonl'
 if not log.exists():print(d,'queued');continue
 xs=[json.loads(x) for x in log.open() if x.endswith('\n')]
 step=xs[-1]['step'];s=xs[-1]['seconds']
 recent=xs[-500:];rate=(step-recent[0]['step'])/max(s-recent[0]['seconds'],.1)
 p=a/'exit_code'
 if p.exists():
  print(d,step,'exit',p.read_text().strip(),round(s,1),'s',round(step/s,1),'it/s')
  continue
 live=Path('/proc/'+(a/'train.pid').read_text().strip()).exists()
 print(d,'live',live, step,'age(s)',int(time.time()-log.stat().st_mtime),'it/s',round(step/s,1),'recent',round(rate,1),'eta(min)',round((500000-step)*s/step/60,1),'pass',round(100*st.mean(x['accepted_fraction'] for x in recent),2),'desc%',round(100*st.mean(x['descent_fraction'] for x in recent),1),'gmed',round(st.median(x['grad_norm'] for x in recent),1))
 for f in sorted((a/'eval').glob('report_*.json'))[-2:]:
  v=json.loads(f.read_text());print(v['step'],v['complete'],*[round(v.get(k,0)*1000,4) for k in ['rms_N_1','rms_N_5','rms_N_15','rms_N_15_p90','applied_rms_N_15']],round(v.get('rms_N_remaining_5_15',0)*100,1))
 print((a/'relay.json').read_text() if (a/'relay.json').exists() else 'no relay')
print('queue done',(base/'queue_complete').exists())
