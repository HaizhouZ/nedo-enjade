from pathlib import Path
import json,subprocess
def stats(name,step):
 path=Path(name)/'train.jsonl'
 rows=[json.loads(l) for l in path.read_text().splitlines() if l.endswith('}')]
 if name=='train':
  t0=float(subprocess.check_output(['stat','-c','%W',str(path)],text=True))
  last=rows[-1]
  step=min(step,last['step'])
  ck=path.parent/f'weights_{step:06d}.pt'
  elapsed=(ck if ck.exists() else path).stat().st_mtime-t0+rows[0]['seconds']
 else:
  last=next(r for r in rows if r['step']==step)
  elapsed=last['seconds']
 print(name,step,round(elapsed,1),round(step/elapsed,2),max(l['memory_gib'] for l in rows if l['step']<=step))
 if name=='train': print(last['draws'],last['late']/last['total_valid'],last['total_valid']/last['step']/8)
 return step
if __name__=='__main__':
 stats('../official_fb/train',stats('train',400000))
