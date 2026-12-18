"""CPU-only integration test with simulated nvidia-smi and real subprocesses."""
import os
import sys
import time
from pathlib import Path
import tempfile
from unittest.mock import patch
from training.fb import guard

worker = """
from training.fb.yielding import checkpoint_if_requested
from pathlib import Path
import time, os
root = Path(os.environ['TEST_ROOT'])
ck = root / 'checkpoint'
start = int(ck.read_text()) if ck.exists() else 0
with (root/'history').open('a') as f:
    print(start,time.monotonic(),file=f)
def save():
    tmp = ck.with_suffix('.tmp')
    tmp.write_text(str(start+10))
    tmp.replace(ck)
    (root/'busy').unlink()
if start < int(os.environ['STOP_STEP']):
    (root/'busy').touch()
    while True:
        checkpoint_if_requested(save)
        time.sleep(.01)
"""

def test_resume(real_time=False):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target = 10 if real_time else 20
        with patch.object(guard, 'compute_pids', side_effect=lambda: [99999999] if (root/'busy').exists() else []), patch.dict(os.environ, TEST_ROOT=directory,
                        STOP_STEP=str(target), CUDA_VISIBLE_DEVICES=''):
            opts = {} if real_time else dict(idle=.15,interval=.05,poll=.05)
            assert guard.supervise([sys.executable,'-c',worker],True,**opts)==0
            rows=[x.split() for x in (root/'history').read_text().splitlines()]
            assert [int(x[0]) for x in rows]==list(range(0,target+1,10))
            assert all(float(y[1])-float(x[1])>=opts.get('idle',60) for x,y in zip(rows,rows[1:]))
            print('Restarts:',rows,flush=True)


if __name__=='__main__':
    test_resume('--real-time' in sys.argv)


def test_idle_resets_on_busy():
    with patch.object(guard,'foreign_clients',side_effect=[False,False,True,False,False,False]), \
         patch.object(time,'monotonic',side_effect=[0,5,15,20,25]), \
         patch.object(time,'sleep') as sleep:
        guard.wait_idle(10,5)
        assert sleep.call_count == 5


def test_errors_are_not_restarted():
    for code in (1,75):
        with patch.object(guard,'foreign_clients',return_value=False), \
             patch.object(guard,'wait_idle',side_effect=AssertionError):
            assert guard.supervise([sys.executable,'-c',f'raise SystemExit({code})'],True,poll=.02)==code


def test_busy_no_start():
    with patch.object(guard,'foreign_clients',return_value=True),patch.object(guard.subprocess,'Popen') as start:
        assert guard.supervise(['unused'],False)==75
        start.assert_not_called()


def test_monitor_failure():
    with patch.object(guard,'foreign_clients',side_effect=[False,OSError('monitor unavailable')]), \
         patch.object(guard,'wait_idle',side_effect=AssertionError):
        try:
            guard.supervise(['sleep','10'],True)
        except OSError:
            return
        raise AssertionError('expected failure')


def test_timeout_fallback():
    with tempfile.TemporaryDirectory() as d:
        flag=Path(d)/'started'
        code=f"""from pathlib import Path
import time
p=Path({str(flag)!r})
if not p.exists():
    p.touch()
    time.sleep(20)
"""
        def busy(group=None):
            return bool(group and flag.exists() and not getattr(busy,'fired',False))
        def detect(group=None):
            if busy(group):
                busy.fired=True
                return True
            return False
        with patch.object(guard,'foreign_clients',side_effect=detect):
            assert guard.supervise([sys.executable,'-c',code],True,idle=.05,interval=.02,poll=.02,grace=.05)==0
            assert busy.fired


def test_watchdog_race():
    import subprocess
    from training.fb import yielding
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root/'busy').touch()
        marker = root/'request'
        smi = root/'nvidia-smi'
        smi.write_text('#!/bin/sh\ncase "$*" in *memory.used*) echo 20000;; *) echo 99999999;; esac\n')
        smi.chmod(0o700)
        env=dict(os.environ, PATH=d+':'+os.environ['PATH'], TEST_ROOT=d,
                 STOP_STEP='10',CUDA_VISIBLE_DEVICES='',GPU_YIELD_REQUEST=str(marker))
        script=Path(yielding.__file__).with_name('watch.py')
        result=subprocess.run([sys.executable,script,d,'18432',sys.executable,'-c',worker],
                              env=env,timeout=5,start_new_session=True)
        assert result.returncode==75 and marker.exists()
        assert (root/'checkpoint').read_text()=='10'


def test_keep_memory_same_process():
    code = """
from training.fb.yielding import pause_if_requested
from pathlib import Path
import os, time
root=Path(os.environ['TEST_ROOT'])
(root/'pid').write_text(str(os.getpid()))
while not (root/'drained').exists():
    pause_if_requested(lambda: (root/'drained').touch())
    time.sleep(.005)
(root/'continued').write_text(str(os.getpid()))
"""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        def busy(group=None):
            if group is None or not (root/'pid').exists():
                return False
            if not (root/'drained').exists():
                return True
            if not (root/'continued').exists():
                assert (root/'pid').read_text() == str(group)
            return False
        with patch.dict(os.environ, TEST_ROOT=directory, CUDA_VISIBLE_DEVICES=''), \
             patch.object(guard,'foreign_clients',side_effect=busy):
            assert guard.supervise([sys.executable,'-c',code],False,keep_memory=True,
                                   idle=.08,interval=.02,poll=.01)==0
            assert (root/'continued').read_text()==(root/'pid').read_text()


def test_nvml_resize_and_filter():
    import ctypes as ct

    def query(device, count, entries):
        size = ct.cast(count, ct.POINTER(ct.c_uint))
        if size[0] < 33:
            size[0] = 33
            return 7
        entries[0].pid = os.getpid()
        entries[1].pid = 99999999
        size[0] = 2
        return 0

    with patch.object(guard, '_monitor', return_value=(None, query)):
        assert guard.compute_pids() == [os.getpid(), 99999999]
        assert guard.foreign_clients(os.getpgrp())
    with patch.object(guard, 'compute_pids', return_value=[os.getpid()]):
        assert not guard.foreign_clients(os.getpgrp())


def test_hold_timeout_skips_checkpoint_wait():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        code = """
from pathlib import Path
import os,time
root = Path(os.environ['TEST_ROOT'])
(root/'ready').touch()
while True:
    if Path(os.environ['GPU_YIELD_REQUEST']).exists():
        (root/'checkpoint_requested').touch()
    time.sleep(.002)
"""
        def busy(group=None):
            return group is not None and (root/'ready').exists()

        with patch.dict(os.environ, TEST_ROOT=directory, CUDA_VISIBLE_DEVICES=''), \
             patch.object(guard, 'foreign_clients', side_effect=busy):
            assert guard.supervise([sys.executable, '-c', code], False, keep_memory=True,
                                   hold_grace=.05, grace=.3) == 75
            assert (root/'ready').exists()
            assert not (root/'checkpoint_requested').exists()
