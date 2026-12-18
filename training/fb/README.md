# Mixed FB training

Use this directory for the 500k run. The other trainers in the repository include
earlier experiments. The FB worker uses native dual-state contact, exact SMCG
during training, a detached vertex head, batched Muon and AdamW. Validation
uses the learned head on the same 47 held-out frames every 50k updates.

## Prepare

Use Linux, CUDA 13 and the [enjade nedo branch](https://github.com/HaizhouZ/enjade/tree/nedo)
at commit 6e24f50fd49d4968d869edd75363fff3b6a934a3. Follow its docs/build.md
developer build with Ninja and the separate CuTe build interpreter. The training
allocator depends on this version of enjade. Use the default build/cmake and
build/native paths. The runtime here used PyTorch 2.14.1+cu130 with Triton.
Install a compatible CUDA build of PyTorch with torch.optim.Muon first.

From this repository root, with the training environment active, run

```bash
export ENJADE_ROOT="$(realpath ../enjade)"
python -m pip install -e . -r "$ENJADE_ROOT/requirements-kernel.txt"
python training/build_pair_contact.py
```

The build uses enjade's build/kernel-env or .build-env interpreter. It applies
the branch's pair-contact patch in .enjade-training and builds separate
libraries for online physics. The original native libraries remain available
for validation. Rebuild after changing the enjade checkout.

## Run

Access to the [dataset](https://huggingface.co/datasets/harperXz/nedo-enjade)
and [trained weights](https://huggingface.co/harperXz/nedo-enjade) is restricted.
After downloading the dataset archive, run

```bash
unzip -q nedo-fb-dataset.zip -d data-fb
python -m training.fb.launch data-fb outputs/fb --check-only
python -m training.fb.launch data-fb outputs/fb
```

The CPU check verifies the manifests, file presence and validation panel.
The full command starts from seed 42, or resumes an existing trusted checkpoint
in the same directory with unchanged data paths. Use a dedicated GPU 0.
The worker monitors 16 GiB usage and the external watchdog stops the process
at 18 GiB total device usage, including other processes. Re-run the launcher
after resolving a worker error. It stops on failure instead of retrying CUDA faults.

The worker runs batches of 16 (human cap 8), 10/20/30 corrections and adaptive
sampling. It saves checkpoint.pt and step snapshots, with metrics in metrics.jsonl.
The supervisor evaluates raw and EMA weights, adjusts the learning rate and
writes best-inference.pt. For optional W&B logging, install wandb and run
`python /absolute/path/to/training/fb/sync.py` from the output directory
with WANDB_ENTITY set. Use a unique output directory name for each W&B run.
The archived model ZIP contains the selected 350k weights and 500k training
state. Its saved paths refer to the original training machine.

## Yield GPU 0 to other compute users

For restartable training on a shared workstation without MPS, run from the
repository root with the same data and output paths on every restart.

```bash
python -m training.fb.guard --resume-on-idle python -m training.fb.launch data-fb outputs/fb
```

The guard uses compute PIDs and a private process group. It queries NVML directly with a 5 ms sleep between checks while running.
The polling interval is not a latency guarantee. Another client triggers a checkpoint request at a completed
update boundary. After a 2 s grace period the guard terminates its process
group, allowing up to 1 s before escalation. If interrupted during initialization,
compilation or validation, the launcher uses the last complete checkpoint.
In-memory rollouts are rebuilt. While waiting, the guard samples every 5 s
and requires 60 s of observed idle time. A normal exit or an unrelated error
stops supervision. This is best effort, not a reservation. It cannot prevent
an allocation race or detect activity between polls. Only run trusted jobs
that remain in their original process group and support automatic restart.

To keep the CUDA context, graph and allocations resident during contention, run

```bash
python -m training.fb.guard --keep-memory python -m training.fb.launch data-fb outputs/fb
```

Before each correction or validation replay the worker checks for a pause.
On request it synchronizes its
CUDA streams and acknowledges the pause. It submits no further kernels until
other compute clients have been absent for 60 seconds. This retains VRAM and
may prevent another process from allocating memory. Use --resume-on-idle when
other users need the memory too. If the worker does not acknowledge within 100 ms, the guard sends SIGTERM
to its private process group and allows 50 ms before SIGKILL. This can lose
progress since the last saved checkpoint. Already submitted kernels cannot
be recalled. For hard deadlines, keep training off the controller GPU for
the entire control session, including startup. An idle client with a live CUDA context still counts as busy.
