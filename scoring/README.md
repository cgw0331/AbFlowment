# Scoring — two-stage ΔG protocol

Every design from every model goes through the same protocol in the same environment.

```bash
conda activate rosetta          # the driver runs here
python relax_eval_v6.py \
    --compare-root <root>/ \
    --models M1 M2 ... \
    --workspace <scratch>/ \
    --out-csv <out>.csv \
    --n-jobs 20 --stage1-timeout 300 --max-iter 500
```

`--compare-root` expects `<root>/<model>/run/<ctx_dir>/`. If your sampler wrote a
two-level layout, symlink a `run` level in; the driver will not find the contexts
otherwise.

## The two stages

1. **PDBFixer → OpenMM AMBER99 minimization**, with the designed loop restrained.
   Launched as a subprocess in the `omm` environment because the CUDA OpenMM build
   and PyRosetta cannot share an environment.
2. **PyRosetta FastRelax** with CDR-H3 flexible, then **InterfaceAnalyzer**
   (`set_pack_input=True`, `set_pack_separated=True`) for ΔG and buried surface area.

Partners are derived from the context identifier: `1a14_H_L_N` → `HL_N`. The CDR-H3
range comes from `metadata.json`.

The run is **resumable** — it reads the output CSV and skips finished jobs. Columns:
`model, ctx, sample, stage1, stage2, relaxed_dG, dSASA, partners, elapsed_s1,
elapsed_s2, kept, error`.

## Filters applied downstream

A design counts as scored only if `stage2 == 'success'` and
`−200 ≤ relaxed_dG ≤ 100` REU. Values outside that window are unrelaxable interfaces,
not measurements; AbFlow-Opt produced values up to +4221 REU.

The fraction of sampled designs that clear both gates is reported as **dG-V**. It is
a success rate, not an affinity metric.

## Two things that will bite you

- **`--n-jobs` above 20 makes it slower.** The cgroup quota is 20 cores regardless of
  what `nproc` says.
- **Do not compare ΔG across scoring runs.** Re-scoring an identical set of 627
  designs after an environment rebuild moved values with a median of +1.89 REU and an
  IQR of roughly 15 REU, because the OpenMM stage selects its compute platform
  automatically and converges to a different local minimum. Native references barely
  move (median +0.22), which is why the evaluation uses one pooled canonical native
  per context rather than each run's own reference.
