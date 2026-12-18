import json,statistics as st,sys
from pathlib import Path
a=[json.loads(l) for l in Path('train/train.jsonl').read_text().splitlines() if l.endswith('}')]
r=a[-1];t=sum(p['seconds'] for p,q in zip(a,a[1:]) if p['seconds']>q['seconds'])+r['seconds']
s=r['step']
print(s, r['source'], 's',round(t),'rate',round(s/t,1),'eta min',round((500000-s)*t/s/60,1),'max mem',max(i['memory_gib'] for i in a),'accept',round(st.mean(i['accepted_fraction'] for i in a),5),'min grad',min(i['grad_norm'] for i in a))
for row in a[-int(sys.argv[1] if len(sys.argv)>1 else 2):]:print(row['step'],row['source'],*(round(row[k],6) if row[k]!=None else None for k in ('post_fb_rhs_rms_median','post_fb_rhs_rms_p90','descent_fraction','grad_norm','memory_gib')))
