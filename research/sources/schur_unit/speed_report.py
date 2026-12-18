import json
from pathlib import Path
def show(folder):
    rows=[json.loads(l) for l in (Path(folder)/'train.jsonl').read_text().splitlines()]
    a,b=rows[-3],rows[-1]
    assert (a['step'],b['step'])==(100,300)
    rate=200/(b['seconds']-a['seconds'])
    print(folder,rate,8*rate,'samples/s',sum(x['backprop_fraction'] for x in rows[-2:])/2)
    return rate
if __name__=='__main__':
    old=show('speed_bsr')
    new=show('speed_human')
    print('speedup',new/old)
