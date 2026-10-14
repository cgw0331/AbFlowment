# AbFlowment

Binding-energy-aligned flow matching for antigen-specific CDR-H3 antibody design.

Two stages. **Stage 1** trains a conditional flow-matching generator over the CDR-H3
amino-acid identity, Cα position and residue orientation, using a source distribution
built from antibody geometry rather than a generic Gaussian/uniform-SO(3) prior.
**Stage 2** samples candidates from the frozen Stage-1 model, scores them with a
physics-based ΔG protocol, and fine-tunes the generator with a listwise
reference-relative objective so that low-energy candidates become more likely.

This repository holds the code paths that produced the numbers in the paper, the
training/sampling configs that were actually used, the evaluation split definitions,
and the two reported checkpoints. It does not ship the structural database — see
`preprocessing/README.md` for how to rebuild it.

Everything reported is measured on **25 antigen–antibody contexts**, ten designs
each. The 25 are the RAbD benchmark reduced in two steps; `splits/README.md` gives
the derivation and `preprocessing/derive_h3_dup_subsets.py` regenerates it.

## Layout

| Folder | What is in it |
|---|---|
| [`env/`](env) | Conda environments and why there are three of them |
| [`preprocessing/`](preprocessing) | SAbDab → processed tensors, cluster split, duplicate screening |
| [`src/abflowment/`](src/abflowment) | Model and prior implementation, dataset classes |
| [`stage1/`](stage1) | Flow-matching generator training + the four ablation configs |
| [`stage2/`](stage2) | Candidate pool, listwise alignment training, checkpoint export |
| [`sampling/`](sampling) | Design generation, solver/step settings |
| [`scoring/`](scoring) | Two-stage ΔG protocol (OpenMM minimize → Rosetta relax) |
| [`evaluation/`](evaluation) | Fnat / F1 / sDiv / AAR, table and figure generation |
| [`splits/`](splits) | Evaluation context lists and the exclusion files |
| [`checkpoints/`](checkpoints) | `stage1.pt` (AbFlowment) and `stage2_30k.pt` (AbFlowment-opt) |

## Pipeline at a glance

```
SAbDab  ──preprocessing──►  processed tensors + cluster split
                                      │
                      stage1 (flow matching, antibody prior)
                                      │
                        stage1.pt — AbFlowment  (46 MB)
                               │                    │
                        sampling                 stage2
                               │              (candidate pool → NCA)
                               │                    │
                               │      stage2_30k.pt — AbFlowment-opt (16 MB)
                               │                    │
                               └──────► sampling ◄──┘
                                           │
                                   scoring (ΔG)
                                           │
                                     evaluation → tables
```

## Reproducing the paper tables

Every number in the paper comes from these steps in order. Each folder's README
gives the exact command.

1. `preprocessing/` — build the processed dataset and derive the 25-context split
2. `stage1/` — train the generator (or skip and use `checkpoints/stage1.pt`)
3. `stage2/` — build the scored candidate pool and align (or use `checkpoints/stage2_30k.pt`)
4. `sampling/` — generate ten designs per evaluation context for each model
5. `scoring/` — score every design with the same two-stage ΔG protocol
6. `evaluation/` — compute contact metrics and emit the tables

Steps 1–3 are only needed to retrain. Starting from the shipped checkpoints, steps
4–6 reproduce all three tables:

| Table | Script | What it holds |
|---|---|---|
| 1 | `evaluation/make_table1_c25.py` | generation quality and binding energy, 10 model rows |
| 2 | `evaluation/make_table_traj25.py` | energy along alignment training (0 / 10k / 20k / 30k) |
| 3 | `evaluation/make_speed_table25.py` | sampling cost and quality (Euler / RK4 / DiffAb) |

Table 2 needs the intermediate alignment checkpoints, which are not shipped; see
`checkpoints/README.md`.

## Things worth knowing before you run anything

- **Three conda environments are required and they are not interchangeable.**
  PyTorch, PyRosetta and the CUDA OpenMM build do not coexist. See `env/README.md`.
- **The container reports far more CPUs than it can use.** `nproc` says 224; the
  cgroup quota is 20. Every `--n-jobs` in this repository is capped accordingly.
  Oversubscribing makes the Rosetta stage slower, not faster.
- **Scoring is not bit-reproducible across environments.** Re-scoring an identical
  set of designs after rebuilding the environment moves individual ΔG values with an
  interquartile range of roughly 15 REU, because the OpenMM stage picks its compute
  platform automatically. Compare within one scoring run, never across runs.
- **Sampling defaults are not the config defaults.** Until the fix described in
  `sampling/README.md`, the integrator settings in the config files were silently
  ignored and every run used 200 RK4 steps. All paper numbers were produced that way.

## Paths

Nothing in the Python code hardcodes a machine path any more; each root is an
environment variable whose default is the value that produced the published numbers.
Set the ones that differ on your machine.

| Variable | What it points at |
|---|---|
| `ABFLOWMENT_CODE` | the training/model code tree |
| `ABFLOWMENT_DATA` | processed SAbDab tensors and benchmark files |
| `ABFLOWMENT_SAMPLES` | sampling and scoring outputs |
| `ABFLOWMENT_WORK` | split definitions and analysis scripts (this repo) |
| `ABFLOWMENT_PRIORS` | prior data; defaults to `src/abflowment/data_priors` in this repo |
| `ABFLOWMENT_OMM_PYTHON` | the `omm` environment's interpreter, used by the scoring driver |
| `ABFLOWMENT_BASELINES` | baseline output trees (MEAN / dyMEAN / AbFlow) |
| `ABFLOWMENT_RABD58_IDX` | the RAbD58 context list |

The **YAML configs** under `stage1/`, `stage2/` and `sampling/` still carry absolute
paths, deliberately: they are the record of what was actually run. Retarget them in
one line:

```bash
grep -rl /home/jovyan stage1/configs stage2/configs sampling/configs \
  | xargs sed -i "s|/home/jovyan/nca_fmAb_prior/diffab_cohesive_embed|$ABFLOWMENT_CODE|g;
                  s|/home/jovyan/nca_fmAb/diffab_cohesive_embed|$ABFLOWMENT_DATA|g"
```

## Naming

The generator was called `FMab` during development. It is `AbFlowment` everywhere in
this repository: the module is `src/abflowment/models/abflowment.py`, the class is
`AbFlowment`, and configs say `type: abflowment`.

Checkpoints trained before the rename store `model.type: fmab`. The registry keeps
`fmab` as an alias, so the shipped checkpoints load unchanged and emit a
`DeprecationWarning`. New configs should use the new name.

## Citation

Paper under submission. Citation will be added on acceptance.
