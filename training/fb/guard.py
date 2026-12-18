"""GPU 0 guard. --resume-on-idle requires a checkpoint-aware, restartable command."""
import atexit
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


class _Process(ct.Structure):
    # nvmlProcessInfo_t used by nvmlDeviceGetComputeRunningProcesses_v3.
    _fields_ = [("pid", ct.c_uint), ("usedGpuMemory", ct.c_ulonglong),
                ("gpuInstanceId", ct.c_uint), ("computeInstanceId", ct.c_uint)]


def _check(code):
    if code:
        raise OSError(f"NVML error {code}")


@lru_cache(maxsize=1)
def _monitor():
    # Query the driver without opening a CUDA context or spawning a CLI per poll.
    lib = ct.CDLL("libnvidia-ml.so.1")
    _check(lib.nvmlInit_v2())
    atexit.register(lib.nvmlShutdown)
    device = ct.c_void_p()
    _check(lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)))
    query = lib.nvmlDeviceGetComputeRunningProcesses_v3
    query.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint), ct.POINTER(_Process)]
    return device, query


def compute_pids():
    device, query = _monitor()
    capacity = 32
    while True:
        entries = (_Process * capacity)()
        count = ct.c_uint(capacity)
        status = query(device, ct.byref(count), entries)
        if status == 7:  # NVML_ERROR_INSUFFICIENT_SIZE
            capacity = max(2 * capacity, count.value)
            continue
        _check(status)
        return [entries[i].pid for i in range(count.value)]


def foreign_clients(group=None):
    for pid in compute_pids():
        try:
            if group is not None and os.getpgid(pid) == group:
                continue
        except (ProcessLookupError, PermissionError):
            pass
        return True
    return False


def stop(job, timeout=1):
    # The launcher can exit before its worker, so check the whole private group.
    try:
        os.killpg(job.pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job.poll()
            os.killpg(job.pid, 0)
            time.sleep(.01)
        os.killpg(job.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    job.wait()


def wait_idle(idle, interval):
    since = None
    while True:
        if foreign_clients():
            since = None
        else:
            now = time.monotonic()
            if since is None:
                since = now
            if now - since >= idle:
                return
        time.sleep(interval)


def hold_until_idle(job, hold, request, idle, interval, grace):
    ack = hold.with_suffix('.ack')
    hold.touch()
    deadline = time.monotonic() + grace
    since = None
    while job.poll() is None and not request.exists():
        if not ack.exists():
            if time.monotonic() >= deadline:
                print("No CUDA drain acknowledgement. Falling back to exit.", flush=True)
                return False
            time.sleep(.002)
            continue
        if foreign_clients(job.pid):
            since = None
        else:
            now = time.monotonic()
            if since is None:
                since = now
            if now - since >= idle:
                hold.unlink(missing_ok=True)
                # Don't reuse a stale acknowledgement on the next request.
                deadline = time.monotonic() + grace
                while ack.exists() and job.poll() is None:
                    if time.monotonic() >= deadline:
                        return False
                    time.sleep(.01)
                return True
        try:
            job.wait(timeout=interval)
        except subprocess.TimeoutExpired:
            pass
    return False


def supervise(command, resume, *, idle=60, interval=5, poll=.005, grace=2, keep_memory=False, hold_grace=.1):
    if foreign_clients():
        if not resume:
            return 75
        print("GPU busy. Waiting for uninterrupted idle time.", flush=True)
        wait_idle(idle, interval)
    while True:
        with tempfile.TemporaryDirectory(prefix="nedo-yield-") as directory:
            request = Path(directory) / "pause"
            env = dict(os.environ, GPU_YIELD_REQUEST=str(request))
            hold = Path(directory) / "hold"
            if keep_memory:
                env["GPU_HOLD_REQUEST"] = str(hold)
            job = subprocess.Popen(command, start_new_session=True, env=env)
            urgent = False
            try:
                # Keep the observer responsive even when the training worker is niced.
                try:
                    os.setpriority(os.PRIO_PROCESS, job.pid, max(10, os.getpriority(os.PRIO_PROCESS, job.pid)))
                except ProcessLookupError:
                    pass
                while job.poll() is None:
                    if foreign_clients(job.pid) or request.exists():
                        if job.poll() is not None and job.returncode != 75:
                            return job.returncode
                        if keep_memory and not request.exists():
                            if hold_until_idle(job, hold, request, idle, interval, hold_grace):
                                continue
                            if not request.exists():
                                # A blocked compiler or non-cooperating worker must not
                                # keep submitting work during the checkpoint grace period.
                                urgent = True
                                break
                        print("Yield requested. Waiting for checkpoint.", flush=True)
                        request.touch()
                        try:
                            rc = job.wait(timeout=grace)
                        except subprocess.TimeoutExpired:
                            print("Grace expired. Falling back to last complete checkpoint.", flush=True)
                        else:
                            if rc != 75:
                                return rc
                        break
                    time.sleep(poll)
                else:
                    if job.returncode != 75 or not request.exists():
                        return job.returncode
            finally:
                stop(job, timeout=.05 if urgent else 1)
        if not resume:
            return 75
        print(f"Waiting for {idle}s idle before restarting.", flush=True)
        wait_idle(idle, interval)


def main():
    args = sys.argv[1:]
    keep_memory = args[:1] == ["--keep-memory"]
    resume = keep_memory or args[:1] == ["--resume-on-idle"]
    if resume:
        args.pop(0)
    if not args:
        sys.exit("Usage: python3 gpu_yield.py [--resume-on-idle|--keep-memory] COMMAND [ARG ...]")
    if os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0":
        sys.exit("This launcher only handles physical GPU 0. Check CUDA_VISIBLE_DEVICES.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    return supervise(args, resume, keep_memory=keep_memory)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"GPU guard failed closed: {exc}")
