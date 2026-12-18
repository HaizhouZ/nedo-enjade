"""Wait until a real milestone or an observed health change, never restart on timeout."""
import subprocess,time,sys,os,json,pathlib
r=pathlib.Path('corrected')
target=int(sys.argv[1])
sec=int(sys.argv[2]) if len(sys.argv)>2 else 240
stop=time.monotonic()+sec
def status(job):
    p=subprocess.run(['systemctl','--user','show','nedo-dual-stable-'+job,'-p','MainPID','--value'],text=True,capture_output=True)
    pid=int(p.stdout.strip() or 0)
    return pid and pathlib.Path(f'/proc/{pid}').is_dir()
def line(log):
    if not log.is_file():return {}
    try:
        tail=log.read_bytes()[-16000:].splitlines()
        return json.loads(tail[-1])
    except Exception:return {}
a=r/'alerts.jsonl'
last=a.stat().st_size if a.is_file() else 0
offset=last
while time.monotonic()<stop:
    now=line(r/'run/train.jsonl')
    if not now:
        time.sleep(1);continue
    n=now['step']
    if n>=target:
        print('reached',n);break
    if not all(status(p) for p in ('launch','validate','relay','audit','panels','gradients','accepted')):
        print('unit changed');break
    if time.time()-(r/'run/train.jsonl').stat().st_mtime>125:
        print('slow update',n);break
    if a.is_file() and a.stat().st_size>last:
        with a.open('rb') as f:
            f.seek(offset)
            notices=[json.loads(z) for z in f if z.endswith(b'\n')]
            offset=f.tell()
        # Keep single low-derivative events in the audit log. Wake immediately
        # for other problems or sustained low derivatives in the last 500 steps.
        urgent=[z for z in notices if set(z['issues'])-{'direction_slope','scale_slope'}]
        if urgent:
            print('new notice',urgent[-1]);break
        latest=[json.loads(z) for z in (r/'run/train.jsonl').read_text().splitlines(keepends=True) if z.endswith('\n')][-5:]
        if max(sum(x[key] for x in latest)/len(latest) for key in ('direction_low_fraction','scale_low_fraction'))>.03:
            print('sustained derivative notice',line(a));break
    time.sleep(8)
else:print('verified wait interval elapsed')
subprocess.run([sys.executable,'status.py'])
