import csv,sys
import pandas as pd
from pathlib import Path
def parse(log):
 lines=Path(log+'.log').read_text().splitlines()
 tags=[s.split()[1:] for s in lines if s.startswith('PROFILE ')]
 rows=list(csv.reader(lines[next(i for i,s in enumerate(lines) if s.startswith('"ID"')):]))
 data=pd.DataFrame(rows[2:],columns=rows[0])
 assert len(tags)==len(data)
 data=data[[k for k in data.columns if k.startswith(('dram__','gpu__time_duration','lts__','sm__','l1tex__','smsp__','profiler__replayer_passes'))]]
 data=data.apply(lambda x:pd.to_numeric(x.str.replace(',','',regex=False),errors='coerce'))
 data.insert(0,'frame',[int(t[1]) for t in tags])
 data.insert(0,'name',[t[0] for t in tags])
 data.to_csv(log+'.csv',index=False)
 return data
if __name__=='__main__':
 for log in sys.argv[1:]:
  d=parse(log)
  if 'lts__t_bytes.sum' in d:
   b=pd.DataFrame(dict(method=d.name,frame=d.frame,us=d['gpu__time_duration.sum']/1e3,DR=d['dram__bytes_op_read.sum']/1e6,DW=d['dram__bytes_op_write.sum']/1e6,L2R=d['lts__t_sectors_op_read.sum']*32e-6,L2W=d['lts__t_sectors_op_write.sum']*32e-6,L2=d['lts__t_bytes.sum']*1e-6,hit=d['lts__t_sector_op_read_hit_rate.pct'],L2pct=d['lts__throughput.avg.pct_of_peak_sustained_elapsed'],GLD=d['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']*32e-6,SM=d['sm__throughput.avg.pct_of_peak_sustained_elapsed']))
   b.to_csv(log+'_MB.csv',index=False)
   print(b.round(2).to_string(index=False))
  else:print(d.T.head(30))
