import json,sys,os,subprocess,time,datetime,statistics
from pathlib import Path
import numpy as np
root=Path('corrected')
def snapshot():
    logs=[json.loads(x) for x in (root/'run/train.jsonl').read_text().splitlines(keepends=True) if x.endswith('\n')]
    step=logs[-1]['step'];z=logs[-1]
    rows=logs[-50:]
    def seq(k,src=rows):return [x[k] for x in src if x.get(k)!=None]
    pub=json.loads((root/'relay.json').read_text()) if (root/'relay.json').is_file() else None
    print(datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S'),'step',step,'scene',z['source'],'files',len(list((root/'run').glob('weights_*.pt'))),'synced',pub)
    print('recent',len(rows),'speed',round(statistics.harmonic_mean(seq('steps_per_s')),2),
        'throughput',round(z['steps_per_s'],2),'accepted',round(np.mean(seq('accepted_fraction')),4),
        'backprop',round(np.mean(seq('backprop_fraction')),5),'skips',sum(seq('skipped_updates')),'nonzero',min(seq('nonzero_seed_samples')),
        'merit>1e6',sum(seq('merit_gt_1e6')),'max',round(max(seq('merit_max')),4))
    print('grad norm',round(z['grad_norm'],4),'max',round(max(seq('grad_norm')),2),'peak slope',round(np.mean(seq('peak_direction_slope_mean')),4),
          'min ctrl slope',float('%.2g'%min(seq('controller_slope_min'))),
          'scale',round(min(seq('log_scale_min')),2),round(max(seq('log_scale_max')),2),
          'mem',round(max(seq('memory_gib')),2),'age',round(time.time()-(root/'run/train.jsonl').stat().st_mtime,1))
    if step>=4400:
        a=np.array([(i['steps_per_s'],i['step']) for i in logs if i['step']>1 and i.get('steps_per_s',0)>0])
        speed=statistics.harmonic_mean(a[-528:,0])
        print('last <=52800',round(speed,1),'remaining min',round((500000-step)/speed/60,1))
    for u in ['launch','validate','relay']:
        proc=subprocess.run(['systemctl','--user','show','nedo-dual-corrected-'+u,'--property=MainPID,ActiveState,Result','--value'],capture_output=True,text=True)
        print(u,' '.join(proc.stdout.split()),end=' | ')
    print()
    checks=sorted((root/'checks').glob('*.json'))
    if checks:print(checks[-1].read_text())
if __name__=='__main__':snapshot()
