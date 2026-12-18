from pathlib import Path
import shutil,torch,time
while True:
 p=Path('run/checkpoint.pt')
 with p.open('rb') as f:
    obj=torch.load(f,weights_only=True,map_location='cpu')
    n=obj['step'];dst=Path(f'snapshots/{n}.pt')
    if not dst.exists():
        f.seek(0)
        with dst.open('wb') as o:shutil.copyfileobj(f,o)
        print(n,flush=True)
 if n==500000:break
 time.sleep(32)
