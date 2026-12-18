import os,sys
from pathlib import Path
src=Path("benchmark_stages.py").read_text()
src=src.replace("run/weights_050000","run/weights_180000").replace("for fr in range(5):","for fr in range(2):").replace("   ok,finite", """   if fr and it==3:torch.cuda.cudart().cudaProfilerStart()
   if fr and it==15:
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    return
   ok,finite""")
exec(src)
