import json
import pathlib
import signal
import subprocess
import sys
import time

root = pathlib.Path(sys.argv[1])
limit_mib = int(sys.argv[2])
command = sys.argv[3:]
child = subprocess.Popen(command)
(root / "trainer.pid").write_text(f"{child.pid}\n")
with (root / "gpu-watch.jsonl").open("a", buffering=1) as report:
    def record(**payload):
        print(json.dumps({"timestamp": time.time(), "pid": child.pid, **payload}), file=report)

    def stop(*_):
        if child.poll() is not None:
            return
        child.terminate()
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    peak = 0
    last_report = 0
    record(event="started", cap_mib=limit_mib)
    while child.poll() is None:
        try:
            result = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=2,
            )
            used = int(result.strip())
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            record(event="measurement_error", error=str(exc))
            used = None
        if used is not None:
            peak = max(used, peak)
            if used >= limit_mib:
                record(event="cap_triggered", used_mib=used, peak_mib=peak, cap_mib=limit_mib)
                stop()
                break
            if time.monotonic() - last_report >= 5:
                record(event="sample", used_mib=used, peak_mib=peak)
                last_report = time.monotonic()
        try:
            child.wait(timeout=0.4)
        except subprocess.TimeoutExpired:
            pass
    record(event="exited", exit_code=child.returncode, peak_mib=peak)
sys.exit(child.returncode)
