# Stage 1 — flow-matching generator

Trains the conditional generator over CDR-H3 amino-acid identity, Cα position and
residue orientation, conditioned on the fixed antigen–antibody context.

```bash
conda activate fmab
python train.py configs/prior_rot_pos.yml
```

Checkpoints land under `logs_prior_ablation_v3/<tag>_<timestamp>/checkpoints/`. The
paper uses step 100000.

## Configs

| Config | Source distribution | Role |
|---|---|---|
| `prior_rot_pos.yml` | anchor position + Ramachandran-SO(3) rotation | **AbFlowment**, the model used throughout |
| `prior_rot_so3.yml` | rotation prior only | ablation row "+ rotation prior" |
| `prior_pos_anchor.yml` | position prior only | ablation row "+ position prior" |
| `plain_no_prior.yml` | generic Gaussian / uniform SO(3) | ablation row "no prior" |

All four share the architecture, the optimizer (Adam, lr 1e-4, batch 16, seed 2026),
the 100k-step budget and the same exclusion file. Only the source distribution differs.

## What the ablation showed

The prior is not an increment, it is a precondition. At 100k steps the no-prior
variant still sits at total loss 1.371 and sequence loss 0.687, barely moved from
1.407 at 20k. Every variant with the antibody-informed source reaches 0.476 and 0.035.

On the evaluation set the prior raises Fnat_H3 monotonically (0.316 → 0.389 → 0.512 →
0.547) while sample diversity falls (4.12 → 1.97 Å). The two move together on every
context, so the diversity the generic source has is spread in directions that do not
recover the native interface.

The prior acts on the structural axis only: AAR goes *down*, 0.327 without it to
0.250 with it.
