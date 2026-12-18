from agent_search import db,parent,emit
# Let archived parents compete. Their code supplies aggregation and the signal layout.
# Children vary the norm transition in the learned message and cross over between readouts.
for _ in range(16):
    p=parent(2)
    s=p.metadata['spec']
    for name in ('review3','root3','root4','root5'):
        for style in (s['aggregate'],'symmetric','balanced_mean'):
            for history in (s['history'],'both','step','force'):
                emit(2,dict(s,unit=name,aggregate=style,history=history),p,
                     'control derivative around the transition from current to history, with history-removal controls',
                     'reviewer' if name=='review3' else 'root')
db.close()
