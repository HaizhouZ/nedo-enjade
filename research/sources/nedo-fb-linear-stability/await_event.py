import time,json,subprocess,sys
from pathlib import Path as P
from results import arms
target=int(sys.argv[1]); end=time.monotonic()+int(sys.argv[2])
cloud=P('../../cloud/stability')
def current(f):
    try:
        with f.open('rb') as fp:
            fp.seek(max(f.stat().st_size-24000,0))
            lines=fp.readlines()
            return json.loads(lines[-1] if lines[-1].endswith(b'\n') else lines[-2])
    except (IndexError,OSError,ValueError):return {}
def unit(name):
    return subprocess.run(['systemctl','--user','is-active','--quiet',name]).returncode==0
def check():
    states={}
    flags=[]
    for arm in arms:
        root=P('jobs')/arm
        f=root/'run/train.jsonl'
        s=current(f)
        k=s.get('step',0)
        states[arm]=k
        local=arm in ['delta'] or (root/'migrated').exists()
        if k>=500000:continue
        if local and not unit('nedo-linear-'+arm):flags.append(arm+' train exit')
        if (local or not (cloud/"released").exists()) and k and time.time()-f.stat().st_mtime > (130 if local else 200):
            frozen=local and subprocess.run(['systemctl','--user','show','nedo-linear-'+arm,'-p','FreezerState','--value'],capture_output=True,text=True).stdout.strip()=='frozen'
            if not frozen:flags.append(arm+' stale training log')
        if k and any(s.get(x) is None for x in ['parameter_norm','readout_norm','controller_norm']):flags.append(arm+' nonfinite parameters')
        if k and s.get('skipped_updates',0)>=98: flags.append(arm+' stopped updates')
    if (cloud/'released').exists() and not unit("nedo-linear-local-continuation") and not (cloud/'final.sha').exists() and not all((P('jobs')/a/'migrated').exists() or states[a]==500000 for a in arms):flags.append('migration')
    if (cloud/'started').exists() and not (cloud/'released').exists():
        if time.time()-(cloud/'mirror.log').stat().st_mtime>160:flags.append('stale mirror')
    for name in ['worker-val']:
        if not unit('nedo-linear-'+name) and min(states.values())<500000:flags.append(name+' stopped')
    return states,flags
while True:
    states,flags=check()
    attained=min(states.values())>=target
    if len(sys.argv)>3:
        arm=sys.argv[3]
        root=P('../nedo-fb-linear-regularized') if arm=='reg' else P('.')
        attained=all((root/'jobs'/a/'checks'/f'{target:06}.json').exists() for a in (arms if arm=='all' else [arm]))
    if flags or time.monotonic()>=end or attained:
        print(time.strftime('%FT%TZ',time.gmtime()),states,flags,flush=True)
        break
    time.sleep(12)
