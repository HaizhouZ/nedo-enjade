# NeDO-FB cloth KKT merit training

Run from the nedo-enjade checkout. Set `O` to the upstream NeDO training checkout at revision `5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4`, and `NEDO_DATASET` to the directory containing `recorded_roots.txt` and its recorded clip directories. Put `$O` first on the Python path for the upstream network and optimizer. The checkout needs the pair-contact enjade build described in training/fb and the upstream training dependencies (including smplx). Use a CUDA device supported by the installed enjade artifacts.

```sh
export PYTHONPATH="$O:$PWD:${PYTHONPATH:-}"
python training/soc_energy/check_free.py
python training/soc_energy/check_contact.py
python training/soc_energy/train.py runs/nedo-fb-kkt-soc-500k --steps 500000
```

At each trial let `r = bulk_gradient - J_post.T @ recovered_lambda` on the free
coordinates. The per-sample objective is `0.5 * sum(r**2) + soc_scalar + soc_vector`.
The two terms use numerical unit references of 1 N² and 1 J, respectively.
The displacement VJP includes inertia, the derivative of the native unconstrained
shell force, and the recovered multiplier on the recorded contact branch. Its
multiplier cotangent is the SOC cotangent minus the post stencil applied to the
free force residual. The incoming dual, contact identities, normals and stencils
are fixed during this derivative. The code applies the bulk derivative directly
to a vector. Checkpoints carry objective ID `enjade-equilibrium-soc-fb-v4`.

Run `python training/soc_energy/verify_merit.py` to match the training scalar and
recovery cotangent expressions against the declarations in `Merit.lean`. From a
mathlib v4.19.0 checkout run `lake env lean /absolute/path/to/Merit.lean`.
Lean checks the real-arithmetic squared-residual objective and smooth-branch
chain rule. The GPU checks above separately test the native force, multiplier
recovery and CUDA implementations.

The upstream network normalizes the backward signal separately for the direction and scale heads per sample. The optimizer averages over the selected batch. This run uses batch and pool size 8, seed 317, a fixed 1/300 s timestep and the official learning rate schedule. The native recorded-scene sampler and FB dual evolution differ from the upstream cubic simulator.

Training saves an atomic full checkpoint and inference weights every 10,000 updates. It resumes from a matching checkpoint in the given output directory. Validation uses held-out trial states at 10,000 and every 50,000 updates. Training logs scalar-component RMS. The validator logs vector RMS per free vertex, which is larger by a factor of sqrt(3) for the same residual. Use `sync_metrics.py HOST:RUN_PATH LOCAL_CACHE` on the machine with W&B credentials to mirror the recorded metrics.
