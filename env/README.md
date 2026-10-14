# Environments

Three conda environments. They are separate because PyTorch, PyRosetta and the CUDA
build of OpenMM cannot be installed together without one of them breaking.

| Name | Used by | Key packages |
|---|---|---|
| `fmab` | stage1, stage2, sampling, evaluation | PyTorch 2.6.0+cu124, BioPython, numpy |

(`fmab` here is the **conda environment** name on the machine these runs were made on, kept so the commands in the other READMEs copy-paste cleanly. It predates the rename of the model to AbFlowment and has nothing to do with it — name your environment whatever you like and substitute it.)

| `rosetta` | scoring (driver) | PyRosetta 4 (2026.25 release) |
| `omm` | scoring (stage-1 minimization, launched as a subprocess) | OpenMM with CUDA, PDBFixer |

The scoring driver runs in `rosetta` and shells out to `omm` for the minimization
step; see `scoring/README.md`.

## CPU quota

`nproc` inside this container reports 224. The cgroup quota is **20 cores**:

```bash
# effective limit
cat /sys/fs/cgroup/cpu.max      # e.g. "2000000 100000" -> 20 cores
```

Passing `--n-jobs 24` or higher to the scoring pipeline oversubscribes and slows the
Rosetta stage down. Every script here defaults to 20.

## GPU

One NVIDIA H200 was used for training and sampling. Sampling timings reported in the
paper were taken on an otherwise idle device, sequentially; running two sampling jobs
concurrently changes wall-clock by up to 2x and makes the timing table meaningless.

## Reconstructing the environments

The exact environment used for the published numbers was rebuilt mid-project, which
is why absolute ΔG values are not comparable across runs (see the top-level README).
Export your own with:

```bash
conda env export -n fmab    > env/fmab.yml
conda env export -n rosetta > env/rosetta.yml
conda env export -n omm     > env/omm.yml
```

PyRosetta requires a license from the Rosetta Commons and is not redistributable, so
it is not pinned here.
