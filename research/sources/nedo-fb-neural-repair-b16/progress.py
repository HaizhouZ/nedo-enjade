from observe import *
def show():
    s=snapshot()
    print(time.strftime("%H:%M:%S UTC",time.gmtime()))
    for tag in ('absolute','raw'):
        res=s[tag]
        path=arms[tag]
        last=(path/'log').read_text().splitlines()[-1][:98]
        print(tag,res['n'],'updates/s',res['updates_per_sec'],'geometric rejects %.2f%%'%(100*res['geometry_failure']),res['feedback'],'/',res['geom'],'skip',res['skipped'],'last5k',res['last5k'],'readout',round(res['readout_norm'],3))
        print('  ',last,'relay', (path/'relay.json').read_text() if (path/'relay.json').exists() else 'none')
        if res['evaluations']:
            k=max(res['evaluations'])
            print('   latest',k,res['evaluations'][k])
    root=Path('../../cloud/neural')
    if (root/'repair-stopped').exists():print('cloud stopped')
    else:print('cloud monitor', (root/'dual-monitor.log').read_text().splitlines()[-1][:60])
if __name__=='__main__':show()
