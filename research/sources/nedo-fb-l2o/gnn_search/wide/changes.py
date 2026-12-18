"""Replace 1-ring readout support and mutate when nonlinear features meet the graph."""
def change(s,i,generation):
    if generation==1:
        for w,d,e in [(96,4,1),(112,3,1),(120,3,1),(96,2,2),(112,2,2)]:
            for route in ['mix','modulate','before','contrast']:
                yield dict(s,graph=route,head='spread',width=w,depth=d,expand=e,
                           nonlin=s['nonlin'] if i%3 else 'project',edge=(i%2==0),
                           stem=['relative','contrast','signed'][i%3])

    if generation==2:
        # Cross different readouts and a channel skip. Ensure the matched control is retained.
        for head in ('raw','slow','light'):
            for skip in (False,True):
                for w,d,e in [(96,4,1),(96,2,2)]:
                    yield dict(s,head=head,edge=bool(i%2),graph=['mix','modulate'][i%2],width=w,
                               depth=d,expand=e,skip=skip,nonlin=['project','gate','dot'][i%3],
                               stem=['signed','contrast','relative'][i//5])
