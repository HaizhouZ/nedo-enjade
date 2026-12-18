"""Hold only this trainer while its 100k async validation and rotation finish."""
from pathlib import Path
import os,signal,time
cwd=Path.cwd()
pid=int(Path('train.pid').read_text())
fd=os.pidfd_open(pid)
p=Path('/proc')/str(pid)
def verify():
    assert (p/'cwd').resolve()==cwd
    assert (p/'cmdline').read_bytes().split(b'\0')[2:4]==[b'code/train.py',b'run']
    assert not Path('exit_code').exists()
verify()
print('armed',pid,flush=True)
while not Path('run/weights_100000.pt').exists():
    verify()
    time.sleep(.25)
assert Path('run/checkpoint_100000.pt').stat().st_size>0
with open('console.log','rb') as log:
    log.seek(max(0,os.fstat(log.fileno()).st_size-8192))
    buf=b''
    while b'async validation 100000 ' not in buf:
        verify()
        buf+=log.read()
        assert b"'step': 100100," not in buf
        time.sleep(.01)
verify()
signal.pidfd_send_signal(fd,signal.SIGSTOP)
for i in range(100):
    if (p/'stat').read_text().split()[2]=='T':break
    time.sleep(.02)
else:raise RuntimeError('pause not confirmed')
print('paused',pid,'after 100k checkpoint, validation child launched',flush=True)
