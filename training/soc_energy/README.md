# NeDO-FB cloth energy training

Run from the nedo-enjade checkout. Set `O` to the upstream NeDO training checkout at revision `5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4`, and `NEDO_DATASET` to the directory containing `recorded_roots.txt` and its recorded clip directories. Put `$O` first on the Python path for the upstream network and optimizer. The checkout needs the pair-contact enjade build described in training/fb and the upstream training dependencies (including smplx). Use a CUDA device supported by the installed enjade artifacts.

```sh
export PYTHONPATH="$O:$PWD:${PYTHONPATH:-}"
python training/soc_energy/check_free.py
python training/soc_energy/train.py runs/nedo-fb-enjade-shell-500k --steps 500000
```

The objective in joules is the sum of the implicit Euler inertial energy, the native enjade membrane and hinge energies, the incremental contact work `-lambda(d) dot (J_post d)`, and the scaled SOC-FB merit on the trial. The inertial target includes gravity. This shifts the scalar by a frame constant. Material coefficients and masses come from the randomized enjade scene. The displacement seed gathers the native shell forces already evaluated at the trial. The scalar uses the same deformation factors, rest angles, prior metric and implicit damping. The membrane potential uses the unprojected material enabled in the recorded training scenes. Both the network input and the post-trial loss use this bulk operator. Normals, stencils and the incoming dual are held fixed for the local contact derivative. The recorded trial branch supplies the derivative of recovered multipliers. The equilibrium force norm is logged as a diagnostic.

The upstream network normalizes the backward signal separately for the direction and scale heads per sample. The optimizer averages over the selected batch. This run uses batch and pool size 8, seed 317, a fixed 1/300 s timestep and the official learning rate schedule. The native recorded-scene sampler and FB dual evolution differ from the upstream cubic simulator.

Training saves an atomic full checkpoint and inference weights every 10,000 updates. It resumes from a matching checkpoint in the given output directory. Validation uses held-out trial states at 10,000 and every 50,000 updates. Training logs scalar-component RMS. The validator logs vector RMS per free vertex, which is larger by a factor of sqrt(3) for the same residual. Use `sync_metrics.py HOST:RUN_PATH LOCAL_CACHE` on the machine with W&B credentials to mirror the recorded metrics.
