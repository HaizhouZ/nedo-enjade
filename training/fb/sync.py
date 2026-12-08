from pathlib import Path
import json,os,time
os.environ.update(WANDB_DIR=os.getcwd(),WANDB_DISABLE_CODE='true')
import wandb
p=Path('.')
with wandb.init(project='nedo',entity=os.environ.get('WANDB_ENTITY'),name='nedo-FB-mixed-10-20-30-500k',id=p.resolve().name,resume='allow',save_code=False,config=dict(seed=42,initialization='random',start_step=0,updates=500000,base_lr=1e-4,decay_start=None,min_lr=1e-7,lr_schedule='constant_then_fixed47_plateau',physics_hz=[30,480],young_pa=[8000,1000000],pair_friction=[0,2],friction_zero_probability=.05,fb_scale=[50,150],batch_size=16,human_batch_cap=8,instance_corrections=[10,20,30],horizon_unlock=5000,max_window=128,validation_corrections=50,continuous_frames=True,bf16=True,full_graph=True,smcg_exact=True,smcg_supervision='vertex',optimizer='batched Muon + AdamW')) as run:
 run.config.update(dict(lr_schedule='constant_then_fixed47_plateau',decay_start=None,ema_start=0,ema_decay=.999,plateau_patience=3,plateau_relative_improvement=.01,plateau_factor=.5,plateau_metric='EMA vertex head, 47 frames, median final force RMS after 50 corrections, 3 repeats, valid count first',fixed47_first_ema=50000,fixed47_interval=50000),allow_val_change=True)
 print('resumed',run.id,run.step,flush=True)
 (p/'wandb.url').write_text(run.url+'\n')
 last=run.step-1
 while not Path('metrics.jsonl').exists():time.sleep(1)
 with open('metrics.jsonl') as f:
  while True:
   offset=f.tell()
   line=f.readline()
   if not line.endswith('\n'):
    f.seek(offset)
    if (p/'complete').exists() or (p/'stop-sync').exists():break
    time.sleep(1);continue
   row=json.loads(line)
   step=row.pop('step')
   if step>last:
    run.log(row,step=step,commit=True)
    last=step
    if step%2500==0:print('logged',step,flush=True)
   if step>=500000:break
