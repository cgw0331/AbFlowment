# Stage 2 — binding-energy alignment

Fine-tunes the frozen Stage-1 generator so that low-ΔG candidates become more likely.

```bash
conda activate fmab
python train_rr_nca.py configs/R3.yml
python export_ckpt.py  <raw_ckpt> <out.pt>     # inject base config before sampling
```

`export_ckpt.py` is required. Raw Stage-2 checkpoints do not carry the base model
config, and sampling from one directly fails with
`'EasyDict' object has no attribute 'type'`.

## The objective

Each training step takes one context, draws K=8 scored candidates from its group so
that the group contains both native-surpassing (ΔΔG<0) and native-inferior (ΔΔG≥0)
members, and minimizes the cross-entropy between

- a **teacher** `softmax(−ΔΔG / β_ΔG)` over the group, and
- a **student** `softmax(s_k / τ)` where `s_k = log π_θ(c_k) − log π_ref(c_k)`.

An optional **HR-Rec** term adds `Σ_k sg(q_k) · ℓ(c_k)`: the per-candidate
reconstruction loss weighted by the teacher's own weights. It pulls the model toward
*reproducing* the candidates the teacher favours, not only ranking them correctly.
Despite the name it is a high-reward reconstruction term, not a hard-negative one.

## Settings actually used (`configs/R3.yml`)

| | |
|---|---|
| β_ΔG scale | 3.0 |
| HR-Rec weight | 0.3 |
| optimizer | Adam, lr 5e-5, batch 2 |
| schedule | plateau (factor 0.8, patience 10) |
| budget | 30,000 iterations, seed 2026 |
| candidate pool | `data/single_round_NCA/ctx_class_4tier_v4_clean.csv` + `integrated_sample_pool.pkl` |
| group size | K = 8 scored candidates per context per update |

The model reported as AbFlowment-opt is the **30,000-iteration checkpoint**
(`checkpoints/stage2_30k.pt`). Table 2 reports the trajectory at 0 / 10k / 20k / 30k;
mean ΔG falls monotonically across those four points. The learning-rate schedule is
plateau-based, so the budget sets where training stops and does not change the
trajectory up to that point.

## A split caveat you should carry forward

The candidate pool was filtered against the 58 PDB entries of the first benchmark —
verified, none survive in the pool. The second evaluation split (19 contexts) was
defined *afterwards* and was never removed. Seven of its eleven distinct PDB entries
are in the pool, covering 13 of the 19 contexts; no context matches exactly, so what
the alignment stage saw are other chain assignments of the same deposited structures.

Consequence: the 19-context split is **Stage-1 held-out, not independent**. The
15-context clean subset carries no overlap with either stage. If you add a new
evaluation split, re-run the pool filter against it.
