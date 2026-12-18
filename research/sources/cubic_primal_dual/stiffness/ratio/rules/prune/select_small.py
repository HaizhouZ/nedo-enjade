from stats import *
for tag in ('fb','prox'):
 src={**json.load(open(tag+'_drop.json')),**json.load(open(tag+'_small.json')),**json.load(open(tag+'_cold.json'))}
 a=stats(tag,'small')
 b=stats(tag,'cold')
 chosen=a.query("n<=12 and ok==10").iloc[0]['name']
 keep=[chosen,chosen+'mix','basemix']
 assert all(k in src for k in keep)
 print(tag,keep)
 Path(f'{tag}_test.json').write_text(json.dumps({k:src[k] for k in keep}))
