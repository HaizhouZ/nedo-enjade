from pathlib import Path
import json,csv,numpy as np
D=Path(__file__).resolve().parent
def read(key):return json.loads((D/(key+'.json')).read_text())
def write(name,header,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def score(r):return r['second'][-1].get('force') if r['second'] else None
def table(key,rows,tags):
    b,c=[{(r['family'],r['name']):r for r in rows if r['tag']==tag}for tag in tags]
    assert len(b)==len(c)==189 and b.keys()==c.keys()
    data=[]
    for name in ['all']+sorted({f for f,n in b}):
        ids=sorted(k for k in b if name=='all' or k[0]==name)
        both=[k for k in ids if b[k]['c2'] and c[k]['c2']]
        data.append([name,len(ids),sum(b[k]['c2'] for k in ids),sum(c[k]['c2'] for k in ids),len(both),sum(score(c[k])<score(b[k]) for k in both),*[v for group in (b,c) for v in np.percentile([score(group[k])for k in both],[50,90,100])]])
    write(key+'_summary.csv','family n original_complete test_complete paired test_lower original_median_N original_p90_N original_max_N test_median_N test_p90_N test_max_N',data)
    write(key+'_pairs.csv','family weight frame orig_1_committed orig_2_committed original_2_N test_1_committed test_2_committed test_2_N',[[*k,b[k]['f'],b[k]['c'],b[k]['c2'],score(b[k]),c[k]['c'],c[k]['c2'],score(c[k])]for k in sorted(b)])
    print(key,data[0])
table('feedback',read('channel_panel'),['retimed','scale_test'])
a=[r for r in read('panel') if r['family'] in ['layered','layered3','layered4','obstacle']]+read('driven')
for r in a:
    if r['tag']=='recorded':r['tag']='aligned'
table('timing',a,['retimed','aligned'])
out=[]
for r in read('channel'):
 t=r['rows'][0];z=r['rows'][-1]
 out.append([r['name'],r['rate'],r['f'],r['k'],r['rep'],r['arm'],max(t['gain']),t['peak'],t['force'],t['q'],t['soc'],r['success'],len(r['rows'])+r['k']-1,z['force']])
write('fork_steps.csv','weight rate frame start_outer rep arm start_max_gain start_max_mm start_force_N start_q_J start_soc_J commit last_valid_outer last_valid_force_N',out)
