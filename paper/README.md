# What Has NeDO Learned? An Optimization Perspective

[Read the paper](NeDO-optimization.pdf) · [Main text](main.tex) · [Experiments](results.tex) · [Appendices](appendix.tex)

This is an anonymous research draft. It uses the preprint option of the [ICML 2027 LaTeX package](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). It has not been submitted or accepted. The document does not assign authorship or an institutional affiliation.

## Build

Run the following commands in this directory. The first needs pdfLaTeX, BibTeX and a TeX Live installation including the recommended fonts, science and extra LaTeX packages. It uses the checked-in vector figures. The other two need Python 3, NumPy 2 and Matplotlib 3.10.

```bash
make pdf
make check
make figures
```

The PDF build writes main.pdf. Run it again after changing the figures. The ICML files here are from the official archive with trailing whitespace normalized. The downloaded ZIP has SHA-256 `d0160e57f2814c65bbe5cf6ac2acfb001e4a3abc0b3061f16e00c5ce76823905`.

## Evidence

The submitted-paper format is independent of the network version. The study probes the two released weights of December 5 and 8 in [NeDO revision 5f9e94f](https://github.com/zhojyu/nedo/tree/5f9e94f583e08d7ce4c195ea3aca3c5883dafaa4). The longer history described in the original paper is outside the scope of the frozen-weight tests. The additional F, C, native FB and MinMap models belong to the [experiment archive](https://github.com/HaizhouZ/nedo-enjade/tree/ce874acd388f0dc4920e12944007d3d94ebb7ddc/research).

| Item | What it contains |
|---|---|
| data/response.csv | Within-state interventions at steps 2, 5 and 15. Values include the exact two-order allocation of log step-length change for eight perturbations per state. |
| data/replay.csv | 11,520 full gradient norms, including step zero and the measurement after 15 updates. Histories are matched within each checkpoint. |
| data/spin.csv | Continuous rotation in degrees for the two arms and their numerical repeats. |
| data/end15.csv | Archived endpoint checks. The original P90 used FP32 interpolation. |
| data/head_*.csv and data/heads.csv | Trial residuals in mN at step 15 and the source summary for controller exchanges. |
| data/rules.csv | Fixed, scheduled and per-observation oracle fits from the common FB sweep. The oracle uses the target at each step. |
| analyze.py and schematic.py | Numeric summaries and all four figures. Percentiles describe observed starts. They are not independent-seed uncertainty intervals. |
| check.py | Numerical checks for perturbations, paired endpoints, rotation, controller exchange and rule scores. |

In a full repository checkout, `make archive-check` also verifies the earlier research snapshot and its six generated tables. See the [experiment protocol](https://github.com/HaizhouZ/nedo-enjade/blob/ce874ac/research/PROTOCOL.md) for the precise computation of applied force, contact gaps and timing boundaries. Additional source records include the saturation audit, controller splice experiments, layer permutations, regression probes and compression tests. The article uses these records alongside the new frozen-input calculations.

## Optional extraction from simulator outputs

The portable source package includes scalar observations and all figures. It excludes model weights, simulator state tensors and environment-specific dependencies. Recreating the frozen forward passes requires a checkout of the upstream revision above, its Python environment, and the original simulation outputs. Set UPSTREAM and OUTPUTS to those two directories and run

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$UPSTREAM" python3 extract.py "$OUTPUTS" "$UPSTREAM"
```

The script reads the official_mechanism/fixed_* terminal measurements, rotation summaries and contact3/official_spin_audit/*_trace tensors. It overwrites data/response.csv, data/replay.csv and data/spin.csv. Use a scratch copy. The remaining CSV files are static measurement exports. Replotting, checking and building the manuscript do not require these private working directories or a GPU.
