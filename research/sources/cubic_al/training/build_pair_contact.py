"""Build isolated NeDO cloth FB kernels using the configured enjade Ninja toolchain."""
from pathlib import Path
import os, shutil, subprocess as sp, shlex, concurrent.futures
root = Path(__file__).resolve().parents[1]
base = Path(os.environ.get("ENJADE_ROOT", root.parent / "enjade"))
dst = root / ".enjade-training"
native = dst / "build/native"
cmake = base / "build/cmake"
kernel_python = next((base / p for p in ("build/kernel-env/bin/python", ".build-env/bin/python") if (base / p).exists()), "python")
def build(target):
    cmds = sp.check_output(["ninja","-C",cmake,"-t","commands",target],text=True).splitlines()
    gen,link = cmds[-2:]
    args = shlex.split(gen.split(" -m enjade.aot.build ")[1].split(" &&")[0])
    output = dst/"generated"/target
    output.mkdir(parents=True,exist_ok=True)
    args[args.index("--output")+1] = str(output)
    args[args.index("--depfile")+1] = str(output/"dependencies.d")
    env = dict(os.environ, PYTHONPATH=str(dst/"src"), PYTHON_CPU_COUNT="2", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",CUTE_DSL_ENABLE_TVM_FFI="0",
               VERTEX_GRID_SYNC_BC=str(cmake/"generated/grid_sync.bc"))
    sp.run([kernel_python,"-m","enjade.aot.build",*args],env=env,cwd=dst,check=True)
    args = shlex.split(link.split("&&")[1])
    args = [x for x in args if not x.startswith("-Wl,--dependency-file=")]
    args[args.index("-o")+1] = str(native/"artifacts"/(target+".so"))
    sp.run(args,cwd=dst,check=True)
    print(target,"ready",flush=True)
def finish():
    import hashlib, json
    path = native/"artifacts/manifest.json"
    manifest = json.loads(path.read_text())
    for target in ("contact_contact_area","contact_recovery","solver_vertex_kernels","assembly_bsr_runtime"):
        file = target+".so"
        data = (path.parent/file).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        for entry in manifest["kernels"].values():
            if entry["file"] == file:
                entry.update(sha256=digest, bytes=len(data))
    path.write_text(json.dumps(manifest,indent=2))
    (dst/"ready").touch()


if __name__ == "__main__":
    (dst/"ready").unlink(missing_ok=True)
    native.mkdir(parents=True,exist_ok=True)
    for src in (base/"build/native").iterdir():
        if src.name == "artifacts":
            shutil.copytree(src,native/src.name,dirs_exist_ok=True)
        elif not (native/src.name).exists():
            (native/src.name).symlink_to(src)
    if not (dst/"pyproject.toml").exists():
        (dst/"pyproject.toml").symlink_to(base/"pyproject.toml")
    shutil.copytree(base/"src/enjade",dst/"src/enjade",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
    sp.run(["patch","-p1","--batch","-i",base.resolve()/"training/nedo/pair_contact.patch"],cwd=dst,check=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(build,["contact_contact_area","contact_recovery","solver_vertex_kernels","assembly_bsr_runtime"]))
    finish()
