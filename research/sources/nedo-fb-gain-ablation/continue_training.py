"""Disable our old idle-only supervisor in place without interrupting its worker."""

import os, signal, sys, select, fcntl
from pathlib import Path

root = Path(__file__).resolve().parent
name = sys.argv[1]
assert name in ("base", "temporal", "global", "both")
pid = int((root / name / "guard.pid").read_text())


def args(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")


def child(pid):
    return int(Path(f"/proc/{pid}/task/{pid}/children").read_text().split()[0])


assert Path(f"/proc/{pid}/cwd").resolve() == root
assert args(pid)[1:] == [
    b"-u",
    b"guard.py",
    b"--keep-memory",
    b"/bin/bash",
    b"worker.sh",
    name.encode(),
]
job = child(pid)
assert (
    args(job) == [b"/bin/bash", b"worker.sh", name.encode()] and os.getpgid(job) == job
)
env = dict(
    x.split(b"=", 1)
    for x in Path(f"/proc/{job}/environ").read_bytes().split(b"\0")
    if b"=" in x
)
hold = Path(env[b"GPU_HOLD_REQUEST"].decode())
assert (
    hold.name == "hold"
    and hold.parent.parent == Path("/tmp")
    and hold.parent.name.startswith("nedo-yield-")
)
supervisor = os.pidfd_open(pid)
worker = os.pidfd_open(job)
assert os.getsid(job) == job and os.getsid(pid) != job
assert not hold.exists()
lock = open(root / name / "lock", "a")
# The old idle supervisor kills the worker in its TERM/finally handler.
# The independent worker session must continue. Only retire the verified supervisor.
signal.pidfd_send_signal(supervisor, signal.SIGKILL)
fcntl.flock(lock, fcntl.LOCK_EX)
print("Retired idle supervisor", pid, "keeping worker", job, flush=True)
(root / name / "worker.pid").write_text(str(job) + "\n")
select.select([worker], [], [])
print("Worker exited", job, flush=True)
try:
    hold.parent.rmdir()
except OSError:
    pass
