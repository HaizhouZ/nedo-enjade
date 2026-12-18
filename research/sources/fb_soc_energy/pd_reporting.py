import uuid
import json
import subprocess
import sys
from pathlib import Path

class TrainingReport:
    def __init__(self,out,objective,*,natural=False):
        self.natural=natural
        import wandb
        identity=out/'wandb.json'
        key=json.loads(identity.read_text())['id'] if identity.exists() else uuid.uuid4().hex[:8]
        self.run=wandb.init(project='nedo',name=out.name,id=key,resume='allow',dir=str(out.resolve()),
                            config={'objective':objective,'steps':500000,'batch':8,'seed':317,'hz':300,
                                    'validation':'fixed seed, one held-out start per family, 15 trial corrections'})
        identity.write_text(json.dumps({'id':key,'url':self.run.url,'project':self.run.project,'entity':self.run.entity}))
        self.run.define_metric('update')
        self.run.define_metric('train/*',step_metric='update')
        self.run.define_metric('val/*',step_metric='update')
    def record(self,record):
        self.run.log({'update':record['step'],**{'train/'+k:v for k,v in record.items() if k!='step' and v is not None}})
    def checkpoint(self,out,step,total):
        if step!=10000 and step%50000 and step!=total:return
        path=out/f'val_{step:06d}.json'
        weights=out/f'weights_{step:06d}.pt'
        subprocess.run([sys.executable,'-u','pd_validate.py',str(weights),str(path),*(['--natural'] if self.natural else [])],check=True)
        val=json.loads(path.read_text())
        metrics={'val/completed':val['complete'],'val/families':val['families']}
        for row in val['records']:
            if row.get('outer') in (1,15) and row.get('valid'):
                metrics[f"val/{row['family']}_r{row['outer']}_force_rms_N"]=row['force_rms_N']
        if val['median_force_rms_N'] is not None:
            metrics['val/median_force_rms_N']=val['median_force_rms_N']
        self.run.log({'update':step,**metrics})
