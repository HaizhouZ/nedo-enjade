import ast,numpy as np
errors=[]
for l in open('verify_shard.log'):
    if '[[' not in l:continue
    z=np.array(ast.literal_eval(l[l.index('[['):]))
    errors.extend(abs(z[:,-2]/z[:,-1]-1))
assert len(errors)==18 and max(errors)<.035
print(len(errors),np.median(errors),max(errors))
