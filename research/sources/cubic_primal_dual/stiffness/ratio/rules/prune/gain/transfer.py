from make import *
out={}
for b in (80,75,70,65,55,40):
 g=97-b
 name=f'b{b}g{g}'
 out[name]=modify(b/100,g/100)
Path('gain/fb_transfer.json').write_text(json.dumps(out))
