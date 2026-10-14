# Sampling

Generates designs for a list of evaluation contexts.

```bash
conda activate fmab
for i in $(seq 0 14); do
  python design_testset.py "$i" -c configs/rot_pos_rabd.yml -o <outdir> -t <tag>
done
```

Output layout: `<outdir>/<tag>_<tag>/<idx>_<ctx>_<timestamp>/H_CDR3/0000.pdb …`, with
`reference.pdb` and `metadata.json` beside it. Everything downstream reads
`metadata.json` for the context identifier and the CDR-H3 residue range.

## Read this before trusting a timing or step count

`design_for_testset.py` builds `sample_opt` for `model.sample()`. Until the fix in
this copy it passed only `pbar`, `sample_structure` and `sample_sequence` — **the
`num_steps` and `solver` keys in the config were silently dropped**, so every run
used the `AbFlowment.sample()` defaults: 200 steps with RK4, i.e. 800 network evaluations.

The copy here forwards both keys when present and keeps the old behaviour when absent:

```python
for _k in ('num_steps', 'solver'):
    if _k in config.sampling:
        _so[_k] = config.sampling[_k]
```

**All numbers in the paper were produced with the old behaviour (200 steps, RK4).**
The inference-cost table was measured separately after the fix. If you re-run the
main results with a config that specifies `num_steps: 100, solver: euler`, you will
get a different — and 6x cheaper — sampling path than the paper used.

## What the step count costs

This is Table 3 of the paper. Measured on the 25 screened contexts, ten designs
each, idle GPU, sampling loop only — nothing else running, because the Rosetta
scoring stage saturates the 20-core quota and contaminates the timing.

Cost is reported as **NFE**, network function evaluations, not steps: an Euler step
costs one evaluation and an RK4 step costs four, so matching on steps would compare
two different compute budgets.

| Sampler | NFE | s / design | Fnat_H3 | sDiv (Å) |
|---|---|---|---|---|
| DiffAb, denoising 100 steps | 100 | 0.678 | 0.377 | 3.14 |
| Euler, 5 steps | 5 | 0.173 | 0.517 | 1.40 |
| Euler, 10 steps | 10 | 0.197 | 0.536 | 1.59 |
| Euler, 20 steps | 20 | 0.246 | 0.542 | 1.72 |
| Euler, 40 steps | 40 | 0.350 | 0.546 | 1.82 |
| Euler, 100 steps | 100 | 0.641 | 0.545 | 1.91 |
| RK4, 5 steps | 20 | 0.249 | 0.544 | 2.01 |
| RK4, 10 steps | 40 | 0.347 | 0.547 | 1.90 |
| RK4, 25 steps | 100 | 0.640 | 0.548 | 1.91 |

Two readings, both from the matched NFE points:

- **Contact recovery follows the budget, not the integrator.** At 20, 40 and 100 NFE
  the two solvers' times agree within 1.2% and their Fnat_H3 within 0.003. Recovery
  is flat above 20 NFE: RK4 gives 0.544 at 20 NFE and 0.548 at 100, a gain of 0.004
  for 2.6× the time. Below 20 NFE it falls.
- **Sample spread follows the integrator.** Euler sDiv drops from 1.91 Å at 100 NFE
  to 1.40 at 5, while RK4 stays between 1.90 and 2.01 across the sweep. At a matched
  20 NFE the two give 1.72 and 2.01. This matters when the sampler feeds a
  best-of-k search.

**The main results were not sampled at any of these budgets.** Tables 1 and 2 used
RK4 at 200 steps — 800 NFE, about 4.1 s per design — because of the config bug above.
Reproducing them means keeping 200 RK4 steps, which is what
`configs/clean25_abflowment.yml` and `configs/clean25_abflowment_opt.yml` set
explicitly. The sweep above says that budget buys nothing over 20 NFE on contact
recovery.
