"""Mirror a remote run's JSON metrics to W&B using the caller's local credentials."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import uuid

import wandb


def main(remote, cache):
    cache.mkdir(parents=True, exist_ok=True)
    identity = cache / 'wandb_id'
    if not identity.exists():
        identity.write_text(uuid.uuid4().hex[:8])
    position = cache / 'relay.json'
    saved = json.loads(position.read_text()) if position.exists() else {}
    last = saved.get('train', 0)
    last_val = saved.get('validation', 0)
    with wandb.init(project='nedo', entity='mim-atari', name='official-bulk-soc-fb-500k',
                    dir=str(cache.resolve()), id=identity.read_text().strip(), resume='allow',
                    save_code=False, config=dict(seed=317,batch=8,hz=300,steps=500000)) as run:
        (cache/'run_url').write_text(run.url)
        run.define_metric('train/*',step_metric='update')
        run.define_metric('val/*',step_metric='val_update')
        while last < 500000 or last_val < 500000:
            result = subprocess.run(['rsync','-at','--include=train.jsonl','--include=val_*.json',
                                     '--exclude=*',remote.rstrip('/')+'/',str(cache)+'/'])
            if result.returncode:
                time.sleep(15)
                continue
            metrics = cache/'train.jsonl'
            if metrics.exists():
                with metrics.open() as f:
                    for line in f:
                        if not line.endswith('\n'):
                            break
                        row=json.loads(line)
                        step=row.pop('step')
                        if step>last:
                            run.log({'update':step, **{'train/'+k:v for k,v in row.items() if v is not None}})
                            last=step
            for path in sorted(cache.glob('val_*.json')):
                val=json.loads(path.read_text())
                if val['step']>last_val:
                    values={f"val/{r['family']}_r15_force_rms_N":r['force_rms_N']
                            for r in val['records'] if r.get('outer')==15 and r.get('valid')}
                    run.log({'val_update':val['step'], 'val/completed':val['complete'],
                             'val/families':val['families'], 'val/median_force_rms_N':val['median_force_rms_N'], **values})
                    last_val=val['step']
            tmp=position.with_suffix('.tmp')
            tmp.write_text(json.dumps({'train':last,'validation':last_val}))
            tmp.replace(position)
            time.sleep(10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('remote',help='Host and rsync path of the training output directory')
    parser.add_argument('cache',type=Path)
    args=parser.parse_args()
    main(args.remote,args.cache)
