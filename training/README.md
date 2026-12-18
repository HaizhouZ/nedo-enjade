# NeDO training reconstruction

The trainer minimizes the incremental potential after each learned update. It uses the released 9-channel network and Warp force kernels, and passes the analytical gradient at the proposed positions into PyTorch. Each backward pass covers one optimization iteration. It normalizes the position gradient by its per-instance RMS, samples eight instances from a pool of twelve, disables DAT, and advances physical time after each instance's sampled iteration budget. The rollout curriculum unlocks longer horizons every 5,000 updates. Muon handles matrix weights and AdamW handles biases and normalization parameters, with cosine learning-rate decay for both.

## Cubic contact ablations

Run a 6,000-update pilot with the original 500,000-update cosine schedule and full-stiffness validation.

```bash
python train.py --production --data .cache/data --seed 317 --stop-after 6000 \
  --save-every 6000 --validate-every 6000 --output outputs/cubic-heads --head-norm
```

Use separate output directories when comparing these independent switches against the default.

- `--head-norm` normalizes the direction and log-scale adjoints separately per mesh and divides each by the sampled batch size. The earlier per-mesh RMS multiplier cancels in the two L2 normalizations for nonzero gradients. Forward predictions are unchanged for fixed weights.
- `--official-optim` moves the last matrix of each head to AdamW, selects Muon's `match_rms_adamw` learning rate adjustment and sets both weight decays to 1e-6. Production retains batched Muon.
- `--contact-ramp` scales body and cloth contact stiffness from 1/300 to 1 over 100,000 updates. Compare validation energies at full stiffness across runs.
- `--stretch-reset` drops a continuing episode at the frame boundary if over 5% of edges exceed four times rest length. Completed episodes already reset.

The garment list, sampling and collision kernels remain those of this reconstruction. Resume with the same switches.

## Data preparation

From the repository root, download the public auxiliary packages and VTO T-shirt files using `bash training/fetch_data.sh`. The command requires `uv`, `curl`, `jq`, and `unzip`. The default destination is `.cache/data`. Use only the trusted upstream pickles and your own licensed SMPL files. The trainer reads the VTO pose and translation arrays and uses no simulated cloth trajectories as targets.

Export the female and male SMPL pickles with a Python environment that has NumPy, SciPy and Chumpy installed:

```bash
python training/convert_smpl.py /path/to/smpl .cache/data/smpl
```

The 56 VTO IDs serve as the CMU sequence list. Pass the AMASS CMU directory with `--amass` to prefer its original recordings for matching IDs; missing IDs use the VTO SMPL parameters. The code interpolates joint rotations with quaternion SLERP and uses the upstream garment skinning weights and shape/pose blend shapes. The garment selection is recorded in `training/garments.txt`. For edges adjacent to more than two triangles, training keeps the triangles and omits the ambiguous bending hinge.

## Run

```bash
.conda/bin/python train.py \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --steps 120 --log-every 10 --output outputs/train-smoke
```

Omit `--amass` to use VTO for all 56 motions. The default run length is 500,000 updates. Each run records the garment names, grid counts, and motion sources in `data.json`, and training metrics in `metrics.jsonl`. The periodic `checkpoint.pt` is compatible with `infer.py --weights`.

The paper gives the asset sources, counts, and a figure. Exact garment IDs and motion preprocessing choices remain unverified. This implementation uses the public network's shorter history and public solver's contact model. The smoke run exercises the first rollout horizon. It verifies CUDA training and checkpoint loading, with paper-level convergence and runtime still to be measured.

Sources: [NeDO paper, Sections 3.3 and A–B](https://zhoujingyu.com/nedo.pdf), [HOOD](https://github.com/dolorousrtur/hood), [ContourCraft](https://github.com/dolorousrtur/ContourCraft), and [VTO](https://github.com/isantesteban/vto-dataset).

## Throughput benchmark

Use the default batch size 8, pool size 12, FP32 network, and 500,000-update cosine schedule. Set `--stop-after` to cap the benchmark without changing the schedule:

```bash
.conda/bin/python train.py \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --stop-after 6000 --log-every 500 --output outputs/benchmark-paper
```

The training loop reads collision-refresh and stability decisions in batches and computes scalar energy only on logging steps. Each backward pass still uses the analytical potential gradient at the proposal. `metrics.jsonl` reports cumulative training-loop seconds and steps per second, excluding data loading and initial pool construction. Use `--bf16` to measure network autocast separately.

### Graph batching and compilation

Add `--packed` to evaluate the eight sampled meshes as one disjoint graph. The network computes each mesh's scale independently, and Warp still evaluates the same per-instance contact and energy gradients. Add `--compile` to test PyTorch Inductor. With `--packed`, Inductor compiles the shared encoder; with individual meshes, it compiles the network forward and backward. The checkpoint uses the same parameter layout in every mode.

On the RTX PRO 6000 Blackwell, a 1,200-step comparison with the same data, seed, and training schedule gave these throughputs for steps 201–1,200. The first 200 steps are excluded from this column, and later recompilation still counts. Total time includes startup and checkpoint saving.

| Configuration | Steps/s, 201–1,200 | Total time |
| --- | ---: | ---: |
| Individual meshes | 72.8 | 21.0 s |
| Individual meshes with Inductor | 77.6 | 25.5 s |
| Packed graphs | 97.9 | 16.6 s |
| Packed graphs with Inductor | 87.8 | 29.5 s |

The measured packed configuration uses `--packed` with FP32. The `--stop-after` flag can be omitted for the full schedule.

### Triton neighborhood aggregation

Use `--triton` to select packed graph training with a custom Triton neighborhood mean and backward pass. The backward pass uses the symmetric adjacency constructed by the solver. The remaining network and physics use PyTorch and Warp.

With batch size 8 and pool size 12, the 6,000-step training loop took 63.5 seconds with `--triton` and 64.4 seconds with `--packed`. On one packed graph of 42,973 vertices with 96 FP32 features, the standalone aggregation forward and backward took approximately 0.06 ms in Triton and 0.19 ms with PyTorch embedding bags. The small end-to-end difference makes either configuration suitable.

### JAX comparison

The optional `--jax` path runs the packed graph encoder, graph blocks, and direction head in JAX/XLA. PyTorch keeps the input features, scale head, parameter updates, and checkpoint format. Warp still evaluates the same physics gradients. The bridge uses DLPack on the GPU, and the variable mesh batch sizes are bucketed to limit recompilation. The benchmark uses FP32.

Install CUDA JAX in the project environment. Use `jax[cuda13-local]` with a compatible local CUDA toolkit, or see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for the CUDA wheels.

```bash
.conda/bin/python train.py --jax \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --stop-after 6000 --log-every 500 --output outputs/benchmark-jax-paper
```

On the RTX PRO 6000 Blackwell, the 6,000-step JAX loop took 145.7 seconds including XLA compilation inside the loop, compared with 63.5 seconds for Triton. In steps 5,001–6,000, JAX sustained 81.5 steps/s and Triton sustained 99.6 steps/s. Both runs used seed 0, batch size 8, pool size 12, and the same 500,000-step learning-rate schedule.

### PyG with cuGraph-PyG graph storage

`--cugraph-pyg` stores each template topology through the cuGraph-PyG GraphStore and WholeGraph. The returned topology is cached in canonical CSR form. The packed network uses PyG `spmm` for full-neighborhood aggregation and divides by each vertex's degree. The batch selection and per-instance Warp physics follow the other backends.

This variant was tested with PyG 2.8.1 and cuGraph-PyG 26.10.0 for CUDA 13.

```bash
.conda/bin/python -m pip install \
  "torch-geometric==2.8.1" "cugraph-pyg-cu13==26.10.0" \
  --extra-index-url https://pypi.nvidia.com
.conda/bin/python train.py --cugraph-pyg \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --stop-after 6000 --log-every 500 --output outputs/benchmark-cugraph-pyg-csr
```

The PyG + cuGraph-PyG run took 66.4 seconds for 6,000 updates (90.3 steps/s), compared with 63.5 seconds (94.5 steps/s) for the original Triton run.

### Reusing training geometry and batching Muon

The trainer now shares garment collision grids and graph topology across sequential training queries and shares each body topology and refitted BVH by gender. The inference solver packs its network weights on first use. Each training instance still samples its own material and carries its own simulation state and contact tensors.

```bash
.conda/bin/python train.py --triton --batched-muon \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --stop-after 6000 --log-every 500 --output outputs/benchmark-reuse-triton
```

Batched Muon runs the same number of Newton–Schulz iterations with the same coefficients, optimizer settings and learning-rate schedule as stock PyTorch Muon. The benchmark completed 6,000 updates in 55.1 seconds of training-loop time (108.9 steps/s).

The `--triton` path also batches feature construction and proposal-gradient normalization across all meshes. The feature kernels use a per-mesh scaled RMS reduction to preserve normalization for large and small inputs. The proposal kernels combine the per-mesh RMS and finite-value checks before backpropagation. The PyTorch-only backend retains its original reduction path.

### Batched Triton physics and optimizer CUDA Graph

Use `--triton-physics` to submit the sampled meshes together for vertex inertia, gravity, body-plane contact/friction, membrane stretching, and bending gradients. The trainer still uses Warp for collision queries, cloth self-contact forces, and scalar energy reporting. The port preserves the rest-matrix tensor strides and the existing per-instance material values.

Use `--optimizer-graph` with `--batched-muon` to replay the fixed-shape Muon and AdamW updates. The training loop copies fresh gradients into static graph inputs and writes the cosine learning rate into persistent device scalars. Sampling, variable-size contact handling, and network forward/backward run outside that graph. A standalone test compared eager and graphed parameter updates across changing learning rates.

Use `--resident-motion` to upload the motion quaternions and translations once and sample clips on the GPU. The local 56-motion corpus occupies about 50 MiB in this representation. The data path preserves the sampler and rollout curriculum and avoids moving each newly sampled clip to CUDA during the training loop.

```bash
.conda/bin/python train.py --triton --triton-physics --batched-muon \
  --optimizer-graph --resident-motion \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --stop-after 6000 --log-every 500 --output outputs/benchmark-triton-resident
```

On the RTX PRO 6000 Blackwell at batch size 8 and pool size 12, the last 6,000-step runs took 46.4 s with the earlier Triton path, 36.6 s with batched base physics and the optimizer graph, and 36.4 s with the GPU-resident motion option also enabled. These are training-loop times. The motion change primarily provides a resident data path, with little isolated speed difference in this test.

### Precomputed SMPL joint basis and skinning graphs

Add `--precompute-skinning` to cache the shape-to-joint affine transform and replay SMPL skinning by garment and rollout length. Each replay receives fresh sampled pose and shape inputs and returns independent output tensors for the simulation instance. Collision queries and forces use the evolving simulated cloth state.

With all flags from the preceding benchmark, the same 6,000-step run went from 36.72 s (163.4 steps/s) to 35.41 s (169.4 steps/s), including newly encountered skinning graph captures inside the training loop. In a separate warmed test on the HOOD T-shirt, generating a one-substep clip took about 0.70 ms eager and 0.19 ms with the cache.

### CuTe DSL contacts, wide LBVH, and network TF32

Install `nvidia-cutlass-dsl==4.9.0` and `apache-tvm-ffi` in the existing environment. The contact and BVH kernels use one explicit `cute.compile(..., options="--enable-tvm-ffi")` per device and kernel configuration, then launch compiled code through TVM FFI on the current PyTorch CUDA stream. `--tf32` enables TF32 for the network forward and backward only.

- `--cute-contact` enables batched CuTe vertex–triangle and edge–edge contact forces. The sphere cull runs before the closest-point calculations.
- `--cute-body` enables the Morton-ordered, refittable SMPL BVH and CuTe closest-point and parity queries.
- `--bvh-width` sets the CuTe tree's child fanout. `--bvh-leaf-size` sets the triangle count per leaf and also works with the Warp body implementation.
- Enabling both CuTe switches with `--triton-physics` uses CuTe/Triton/Torch for training physics, including scalar energy reporting. The original inference entrypoint still uses the upstream physics backend.

```bash
.conda/bin/python train.py --triton --triton-physics --batched-muon \
  --optimizer-graph --resident-motion --precompute-skinning --tf32 \
  --cute-contact --cute-block-size 64 --cute-body --bvh-width 4 --bvh-leaf-size 4 \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --stop-after 6000 --log-every 500 --output outputs/benchmark-cute-wide-4
```

Measured with seed 0, batch size 8, pool size 12, and the 500,000-step LR schedule, stopping after 6,000 updates:

| Physics / network mode | Loop time | Steps/s |
| --- | ---: | ---: |
| Prior Triton physics, FP32 network | 35.41 s | 169.4 |
| Prior Triton physics, network TF32 | 33.91 s | 177.0 |
| CuTe self-contact, Warp LBVH leaf size 4, network TF32 | 28.77 s | 208.5 |
| CuTe body BVH4, leaf size 4, CuTe self-contact and native energy, network TF32 | 30.91 s | 194.1 |
| CuTe body BVH8, leaf size 4, CuTe self-contact and native energy, network TF32 | 30.88 s | 194.3 |

The full CuTe route produced no Warp physics launches in a 30-step Nsight Systems capture that included energy reporting. The trace showed CUTLASS tensor-op GEMMs in network forward and backward. The full CuTe checkpoints for BVH4 and BVH8 both completed the upstream 240-step inference smoke test. The 500,000-step training result remains unverified.

## Production training

Use the production preset from the repository root. It keeps the default rollout
curriculum, batch size, pool size, and full learning-rate schedule.

```bash
.conda/bin/python train.py --production \
  --amass $HOME/Documents/HumanML3D/amass_data/CMU \
  --output outputs/train-production
```

The preset uses CuTe cloth self-contact, the Warp body LBVH with four triangles
per leaf, TF32 network matmuls, fused FP32 LayerNorm backward, and CUDA Graphs
for the packed encoder, optimizer and skinning. Use `--production --cute-body`
for CuTe body collision and native energy reporting with BVH4, or add
`--bvh-width 8` to use BVH8.

Encoder captures reuse fixed-address feature and CSR buffers in buckets of
4,096 vertices. Padding rows are disconnected and removed before mesh pooling.
The trainer captures up to 16 buckets per run and uses the eager encoder for
additional shapes. Metrics report bucket and replay counts. The mesh-specific
scale controller runs outside the encoder graph. Collision-refresh flags are
computed alongside proposal validity on CUDA. The device-step graph also
normalizes gradients across valid instances and advances frame counters and
velocities. CUDA conditional optimizer replay checks the device flags before
updating weights. The host reads one status vector after backward to select
collision queries and rebuild expired instances. A partially invalid batch
retries backward using only the valid branches.

Training submits independent cloth grid queries together, reads their size
summaries as a batch, and then packs the contact lists on CUDA. Requests that
reuse the same detector flush the pending group before overwriting its buffers.
Use `--no-batch-contact-queries` to collect each query separately.

Use `--no-encoder-graph` and `--no-fused-layer-norm` to measure each network
change independently, and `--no-device-step` for the previous host-scheduled
path. The production preset also captures collision grid queries. Use
`--no-contact-graph` to run those queries eagerly. Use
`--stop-after 6000 --log-every 500` for a short
comparison with the full learning-rate schedule. Checkpoints use the same
network keys and inference entrypoint in all modes.

On RTX PRO 6000 Blackwell with batch size 8 and pool size 12:

| Configuration | Updates | Loop time | Steps/s |
| --- | ---: | ---: | ---: |
| Previous hybrid baseline | 6,000 | 28.81 s | 208.3 |
| Hybrid with scheduling changes | 6,000 | 28.61 s | 209.7 |
| Hybrid with scheduling and fused LayerNorm | 6,000 | 25.16 s | 238.5 |
| Production hybrid | 6,000 | 24.43 s | 245.6 |
| Production hybrid | 12,000 | 48.86 s | 245.6 |
| Production CuTe BVH4 | 6,000 | 26.60 s | 225.6 |
| Production CuTe BVH8 | 6,000 | 26.45 s | 226.9 |

The 12,000-step run replayed the encoder graph on 11,997 steps. All three
production checkpoints completed the 240-step beam inference example. The
training measurements cover the first three curriculum phases.

With the device-step graph and conditional optimizer, the same 6,000-step
hybrid run took 23.04 s (260.4 steps/s). Capturing the collision grid query as
well reduced this to 22.51 s (266.6 steps/s), with 5,996 device-step replays.
The checkpoint completed the 240-step beam inference example.

Batching contact summary collection raised throughput to 270.6 steps/s.
Batching CSR offset additions and mesh scale updates raised it to 290.3 steps/s
(20.67 s for 6,000 updates), with the same training configuration. The host
still handles contact buffer sizing and replacement sampling.

### Checkpoint validation and W&B

For a tracked production run, install `wandb` in the training environment
and add `--keep-checkpoints --save-every 5000 --validate-every 25000
--wandb-project nedo --wandb-entity YOUR_ENTITY`. Use a fresh output directory
per run. Numbered checkpoints retain the network, optimizer and scheduler
states, and `checkpoint.pt` points to the latest saved state.

Validation reloads the saved network weights and runs four fixed-seed cloth
trajectories drawn from the training asset collection. It checks positions,
velocities and energy for nonfinite values at the end of each frame. It runs
at the first save, at each validation interval, and at the final save.
Training metrics and validation results are logged to W&B. The validated
numbered checkpoints are uploaded as model artifacts.

To continue from a numbered checkpoint, pass `--resume-checkpoint PATH` with
the original training configuration and optimizer setup. The trainer restores
the iteration, model, optimizer and scheduler, and builds a fresh instance
pool. Add `--wandb-run-id ID` to continue logging to the same W&B run.

### AMASS windows aligned to VTO

Use `--motion-windows training/vto-motion-windows.json` with the same AMASS CMU
files to train on AMASS excerpts aligned to the VTO clips. The manifest keeps
the seven VTO-only clips. Frame indices are inclusive and use the source AMASS
sampling rate. Regenerate the manifest with
`python -m training.align_motion_windows --data .cache/data --amass PATH
--output training/vto-motion-windows.json`.

After training, use `python -m training.report_sphere --upstream PATH
--official checkpoints/2026-12-05.pt --run-dir PATH` to compare the official
and trained weights using an unmodified upstream checkout. It saves both
rollouts locally and publishes the comparison metrics to the existing W&B run.

### Training across time steps

Add `--random-dt` to sample each new instance's time step log-uniformly
between 1/480 and 1/30 seconds. It stays fixed for that instance's rollout
and is used for motion interpolation, the physical objective and state
integration. The rollout horizon is shortened as needed to fit the source
clip. Training without the flag uses `physics.dt` from the YAML.

With checkpoint validation enabled, the trainer evaluates the same four
seeded cases at 30, 45, 60, 90, 120, 180, 240, 300, 360 and 480 Hz, for
roughly 0.13 simulated seconds at each rate. Validation reports finite
trajectories and peak P99 edge stretch separately for each time step.
Resume a randomized run with `--random-dt` to restore its sampling state.

### Experimental enjade frictionless plane

With enjade checked out alongside NeDO, use:

```bash
PYTHONPATH=../enjade/src .conda/bin/python -m training.train_enjade_plane \
  --steps 5000 --output outputs/enjade-plane
```

The experiment calls enjade's CuTe FB normal response directly. It trains on
a procedural quadratic membrane against a plane, uses half cloth thickness
plus the configured gap as the plane offset, and carries projected normal
force history between solver iterations. It samples dt, membrane stiffness,
thickness, gap, and the FB soft width. The local loss freezes the enjade
normal force and tangent. The report compares an untrained model, the trained
model, and a direct solve of the same reduced local system at fixed settings.

This experiment excludes tangential friction, coupled rigid bodies, and mesh
self-contact. Its direct solve is a reference for the reduced plane problem.

Add `--contact-context` to expose two per-vertex channels: signed surface
gap divided by half cloth thickness (with an inverse hyperbolic sine
transform) and log compliance relative to 0.001 m/N. The control uses the
same two input slots filled with zeros and the same initialization.

Add `--jacobi-correction` to train a bounded learned correction to a
Jacobi update using the bulk diagonal plus the enjade normal tangent.
The report includes pure Jacobi and a direct local solve under the same
iteration budget. It also evaluates a curved initial profile on a 10×10
mesh while training on a 6×6 mesh.

### Native enjade contact backend experiment

Build enjade's AOT kernels first. Use the same CuTe DSL version at runtime
that was used to build those kernels. With PyTorch available in that
environment, run:

```bash
PYTHONPATH=../enjade/src python -m training.run_enjade_native \
  --weights checkpoints/2026-12-05.pt --resolution 51 --frames 30 \
  --train --verify-matrix --output outputs/enjade-native-contact.json
```

Enjade owns contact detection, shell thickness, FB response, friction, force
recovery and DAT. The adapter replaces the cloth-only primal PCG proposal,
using enjade's assembled right-hand side as input. The optional training path
backpropagates the gradient of the frozen native quadratic, evaluated with a
BSR matrix application checked against native PCG. The experiment is eager,
single-world, and uses a procedural two-layer scene. The full SMPL garment
training pipeline does not use this backend.

To time synchronous batch-8 training with the same native contact path, run
`python -m training.benchmark_enjade_batch --output outputs/enjade-batch8.json`
in the same environment. It initializes from scratch at seed 0 by default.
Use `--weights` explicitly for warm-start or compatibility experiments. It creates eight
copies of the two-layer scene, submits native contact assembly and recovery
for each world, and uses one PyTorch backward and optimizer step per sweep.
The report separates aggregate world frames from optimizer updates. Add
`--close-contact` for the version initialized near the floor.

For the optimized batch timing use `--frame-graph --optimized-network`.
The batch runner coalesces the native finish/next-assembly stage, reuses
stream events, and captures the full fixed-topology frame. TF32 matmuls are
limited to the neural network; contact assembly and the BSR action retain
their native precision. `--update-graph` captures only the PyTorch update
and is tested separately from whole-frame capture.

## Independent-state enjade FB training

Use the enjade runtime with its native AOT artifacts available. From the NeDO repository:

```bash
PYTHONPATH="$ENJADE_ROOT/src" "$ENJADE_ROOT/build/nedo-runtime/bin/python" \
  -m training.train_enjade_no_dat --output runs/enjade-fb --updates 500000 \
  --optimized-network --validate-every 1000 --checkpoint-every 5000
```

Each sampled batch contains 16 independent double-sheet cloth states by
default. Set `--batch-size` to change the number of states. The
solver makes up to 50 learned corrections within one physical timestep
(`--same-frame-iterations`). enjade keeps inertia, velocity, and timestep fixed.
Each correction evaluates the FB force at the proposal and uses it for one weight
update. An accepted candidate and its actual gradient, displacement, and step
scale feed the next correction with detached history. The next timestep starts
from a new sampled state. The default sampler uses 51×51 sheets and 1 mm
thickness, varying separation, height, offset, corrugation, tilt, and velocity.
The training loop gathers forces from shell and contact stencils. The local bulk
diagonal supplies enjade's FB compliance. Global BSR assembly, matrix-vector
products, and solve stages are absent from the training loop.
Each sample draws a timestep log-uniformly from 1/480 to 1/30 s. Both enjade and
NeDO receive that same timestep, with the network conditioned on
`log2(dt / (1/120)) / 2`. Validation evaluates the same held-out states at
480, 240, 120, 60, and 30 Hz and logs metrics for each frequency.

A native error or nonfinite proposal skips the affected sample's correction and
keeps its last valid candidate, force, and history. Other samples in the batch
can still contribute gradients. When every sample skips, optimizer weights and
momentum stay fixed. The skip rate is logged.

Metrics are written to `metrics.jsonl`. The directional derivative uses the
force before the correction. The relative residual compares the force RMS to
the start of the same timestep. Validation reports the first and last
correction. The iteration rate includes sampling, collision detection, force
evaluation, and optimizer updates. CUDA Graph replays one correction at a time.
Use `--no-cuda-graph` to debug in eager mode.
The optional `--fused-contact-filter` path emits VT/EE geometry directly from
the filtered pages. The queued native path is the default.
Matrix weights use batched Muon. Biases, normalization weights, and other
non-matrix parameters use fused AdamW.
Pass `--wandb-project PROJECT` to log to W&B. To continue a run, pass
`--resume runs/enjade-fb/checkpoint.pt` with the same training configuration and set
`--updates` to the desired total update count. Use `--batch-size 8` when resuming
older batch-8 checkpoints.
Use `--weights` to initialize from earlier single-correction runs. A context-free
checkpoint also works, with zero weights on the new dt input. In both cases
the optimizers start fresh.

## Native dual-state enjade training

Run `python -m training.train_enjade_dual` with the same CLI options. Each
correction writes the learned displacement into enjade's trial update and
recovery buffers. Native recovery and DAT publish the anchor, while the force
for training is evaluated at the next native dynamics trial. History uses the
accepted anchor displacement. A native failure retires the affected sample
for the remainder of this timestep, because native recovery may have already
mutated its contact history. The next batch starts from fresh states.

The optional PCG comparison is enabled by default. At 120 Hz it compares the
same held-out states against five enjade outers with an inner budget of 100.
PCG and its warm-start comparison each build fresh native solver owners
so they cannot inherit contact incidence or symbolic BSR state from NeDO
or a previous validation sample. The match metrics only include worlds
with valid results in both paths.
The comparison also records the first NeDO correction after one PCG outer
has provided native contact state, a previous gradient, and accepted motion.
Use `--no-pcg-baseline` to omit these validation runs.

The dual-state entry compiles the PyTorch forward and backward with TorchInductor
by default. Use `--no-compile-network` to debug without compilation. The enclosing correction CUDA Graph remains responsible for
capture and replay. `--inductor-gemm-backends ATEN,TRITON,CUTEDSL` enables
GEMM autotuning with those candidates, subject to shape and dtype support.

The dual-state entry defaults to `--step-rule smcg`. Its bias-free direction
network has no scale head and stores no recurrent scale. The current active
shell, plane and mesh tangents provide a local diagonal `D`, without global
Hessian assembly. The current and previous gradients are preconditioned by
the same `D`; the resulting vectors and the previous accepted displacement
are divided by the RMS of the current preconditioned gradient over active,
unpinned nodes. This uses a local quadratic energy model and preserves the
displacement units of all three inputs before normalization.

The two-dimensional step uses the predicted direction and previous dynamics
trial displacement, with Powell-damped BFGS curvature and a one-dimensional
fallback for a degenerate second direction. The trial secant is independent
of the accepted displacement supplied to the network history. enjade applies
DAT to publish the anchor. Only the independent PCG 5×100 validation baseline
uses line search. Pass `--step-rule learned` to repeat the original scale-head
control.

### ClothTransformer initial states

The local dataset root is `.cache/clothtransformer`. Keep only
`sims_garment_anim_all` and `sims_collision_all_static_1k`; their trajectory
NPZ files contain both meshes and their recorded motion. The adapter in
`training/clothtransformer_data.py` uses a recorded cloth frame and velocity
as initial conditions and interpolates the prescribed collider at the
requested timestep. The source snapshots are at 60 Hz.

Run the native enjade FB/DAT audit from the NeDO checkout with the enjade
runtime environment:

```sh
python -m training.audit_clothtransformer .cache/clothtransformer \
  --clips-per-subset 8 --margin 0.0005 > clothtransformer-audit.jsonl
```

Each record includes the clip, source frame, requested update frequency,
native status and contact count. Use clip-level splits so adjacent frames
from one trajectory cannot appear in both training and validation. The
dual-state trainer still needs a topology-aware sampler for these clips.

For the diverse-object subset, scan for the first cloth–object pair at
120 Hz, then audit frames from three before to twelve after that frame at
480, 120 and 30 Hz:

```sh
report=clothtransformer-object-onset.jsonl
python -m training.scan_clothtransformer_collision .cache/clothtransformer \
  --margin 0.0005 --resume "$report" >> "$report"
```

Resume with the same margin. The JSONL contains one record per trajectory.
A usable entry has `object_contacts > 0` and `status == 0`. Cloth self-contact
alone does not count. The scan tests initial solver states at recorded
frames; it does not run a multi-step simulation.

The online sampler is `training.clothtransformer_online.OnlineClothTransformer`.
Its `sample(subset)` method returns the accepted, initialized native owner and
the sampled physics. Pass the object-onset and garment-audit JSONL paths as
`hints` to favor contact frames. Every proposal reruns native FB/DAT with its
own physical parameters. The optional `log` callback receives both accepted
and rejected proposals with their parameters and native results.

To smoke-test both subsets, run `python -m training.clothtransformer_online
.cache/clothtransformer` in the enjade runtime. Pass `--hint PATH` for each
optional audit file. The CLI emits one JSON record per proposal.

For mixed-corpus training use `python -m training.train_enjade_corpus`
with `--output RUN_DIR` and the same `--hint PATH` audit inputs as the
online sampler. By default it mixes ClothTransformer human garments,
diverse-object cloth, and VTO's recorded cloth. The experimental
`--sources contour_layers` candidate source requires a native-valid
inter-layer contact; the four raw outfits checked so far require clearance
initialization before they can reliably contribute.

The trainer records held-out per-source validation, proposed and accepted
samples, CPU loader wait, total online sampling and correction times.
It uses an atomic checkpoint, with `--resume` to continue a run and
`--wandb-project PROJECT` to sync progress. Trajectory decoding uses a bounded
CPU thread pool, controlled by `--prefetch`. Up to three frames use the same
randomized native world before building another world. GPU training currently
consumes one topology at a time.

D-LAYERS can be selected with `--dlayers .cache/dlayers --sources
dlayers sims_garment_anim_all sims_collision_all_static_1k vto`. The sampler
loads each independently moving garment and the matching SMPL body. A
proposal is accepted only when native status is zero and a contact connects
two different deformable garment meshes. An optional D-LAYERS audit JSONL
passed with `--hint` favors previously accepted frames, with a fresh native
check under the sampled parameters every time.

Use `python -m training.dlayers_data PATH_TO_CLIP --stride 1` to audit all
recorded frames at the three reference update frequencies. Pass a folder
containing a clip's `meta.json` and garment pickles, keeping the source
human-motion directory relative to the dataset's official layout.

### Native enjade tree dataset

Run `python -m training.generate_enjade_tree --output DATA_DIR` to generate
short obstacle and layered trajectories. Each frame uses 20 native outer
iterations with a 10-iteration PCG budget. Roots use a smaller gap and wider
FB compliant region. Each child starts at an accepted parent frame and
uses tighter settings. The archive keeps positions and velocities, plus
the native assembled RHS and its evaluation coordinates at outer indices
0, 4, 9, 14, and 19. A child builds its own contact state under its own
coefficients. The parent link records the starting positions and velocities,
not a new force label for the parent.

`EnjadeTreeDataset.sample_batch` reads paired state/teacher-history buffers
for one topology family without opening a simulation or invoking PCG.
Training and validation split by root, preserving complete branches.

The current tree generator uses enjade's default Hybrid DAT and concurrent
native streams (`--parallel 8` by default). The three tree depths use surface
distances of 0.2–0.4, 0.4–0.7, and 0.7–1.0 mm. Candidate admission and the FB
zero share the configured radius; shell thickness is accounted for by enjade
on both paths. The compliant width is drawn below the radius. The
`part_contact_count` array records cross-part contact counts for each frame.

The optional `training.generate_enjade_human_tree` seeds from checked
ClothTransformer or D-LAYERS frames. Its branches interpolate the recorded body mesh motion and
regenerate cloth states and RHS history with enjade. It records body targets and keeps source clips in a
single split. Use separate dataset directories for different grid resolutions.

The sustained-contact generator defaults to at most 48 timesteps for roots
and 32 for children, stopping once 16 recorded frames contain contact
involving every part. Parent frames are stratified in time across the
available contact frames. `EnjadeTreeDataset.contact_windows(steps=N)`
returns contiguous contact segments and paired RHS histories. Set
`all_parts=True` to require all layers to be engaged in every frame.
Human generation now interpolates the original animated body trajectory
through each branch and records the prescribed targets.

### Continuous dynamic trajectories

`python -m training.generate_enjade_dynamic --output DATA_DIR --seconds 4
--min-duration 4 --layers 4` simulates four free cloth layers above a
prescribed moving support. Use `--layers 1` for a moving obstacle and one
cloth mesh. The four-second filter is applied to continuous committed
time, and records the changing part contacts and late-window cloth speed.
The human generator accepts `--vto .cache/data --min-seconds 4 --depth 1`
to use full motion drivers with the same native settings. Select short
tree states and these longer rollouts independently when measuring
coverage. A terminal native failure removes a trajectory from the
four-second set unless a full valid four seconds were already recorded.

For rotation, pass `--rotation yaw` for horizontal turning, `--rotation
pitch` for rocking, or `--rotation mixed` to alternate the two across
trajectories. Rotation is applied about the support mesh centroid and
composed with its translation. The archives keep both actual vertex motion
and prescribed targets, and the manifest reports the largest difference.

### Rigid platen over cloth resting on the floor

Run `python -m training.generate_enjade_sandwich INPUT_TREE_DIR --output
DATA_DIR`. The generator reuses recorded floor states without replacing
cloth positions or velocities. A free-mass rigid platen descends under
gravity along a vertical prismatic joint with no drive. It uses 20 outer
iterations, 10 PCG iterations, and explicit mesh rigid Hybrid DAT.
`sandwich_frames` identifies frames with a loaded contact path from
the platen, through the cloth layers, to the floor under the platen.
The output includes the platen pose and geometry, cloth state,
layer contact counts, and native assembled force histories.

### Offline teacher training

Use `python -m training.train_enjade_offline --data DATA_DIR [DATA_DIR ...]
--output RUN_DIR --updates 500000 --batch-size 8 --wandb-project nedo`.
The command reads each manifest, screens invalid arrays and mismatched
prescribed boundary frames, and preloads per-topology batches onto the
GPU. For humanoid data it keeps a source clip in a single split. By
default it takes up to 12 evenly spaced contact frames per archive.

This entry point trains the direction-only NeDO with enjade's recorded
state and force sequences. The loss compares the learned direction and
2D SMCG proposal with the recorded teacher displacement. The stored
archives do not contain the Hessian diagonal, so it estimates a bounded
positive diagonal from the preceding secant. No enjade simulation, DAT
filtering, PCG or online rollout runs during the weight update. Validation
reports held-out teacher losses. Use `--resume` to restore the network,
Muon/AdamW states, sample generators and W&B run from the atomic checkpoint.

### Recorded seeds with live enjade rollout

Use `python -m training.train_enjade_corpus --recorded-root DATA_DIR
[DATA_DIR ...] --output RUN_DIR` for closed-loop NeDO training. The sampler
restores a committed frame and a causal force/displacement history from
the preceding physical step. It computes every new proposal's contact
force and local curvature in enjade, and trains from that live force.
The first SMCG step starts without a cross-timestep secant. A guard
rejects any attempt to call the native PCG solver. This entry point
currently handles deformable cloth and prescribed mesh colliders. Dynamic
rigid platens require a separate online force/transition adapter.

The offline teacher entry point above is a separate imitation experiment.
Its throughput and validation losses do not measure live enjade rollout.
