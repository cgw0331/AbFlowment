# Model code

These files are lifted from the working tree at the paths the configs expect. To run
them, place them back under a `diffab/` package (the configs and scripts import
`diffab.models`, `diffab.modules`, `diffab.datasets`).

| File | What it is |
|---|---|
| `models/abflowment.py` | The flow-matching generator (class `AbFlowment`). `sample()` is the inference entry point. |
| `models/_base.py` | Model registry. Keeps `fmab` as an alias for `abflowment` so pre-rename checkpoints load. |
| `modules/priors/position.py` | Position source: `anchor` mode initializes near the midpoint of the two framework residues flanking CDR-H3. |
| `modules/priors/rotation.py` | Orientation source: `ramachandran_so3` draws from the empirical residue-frame distribution of the training set. |
| `modules/priors/sequence.py` | Sequence source: `mask` starts every designed position at a dedicated token. |
| `datasets/sabdab.py` | Stage-1 dataset. Owns the cluster split and `TEST_ANTIGENS`. |
| `datasets/nca_4tier_bank.py` | Stage-2 dataset. Serves scored candidate groups from the pool. |

## The prior is the part that matters

AbFlowment and the DiffAb baseline (not shipped here — get it from the DiffAb
repository) use the same 6-layer encoder, 128 residue features and 64 pair
features. The learned parameter counts are 3.97 M and 4.05 M. DiffAb's checkpoint
is larger overall (7.36 M) only because its rotation diffusion carries 3.31 M of
precomputed IGSO(3) angular tables; flow matching transports rotations along
tangent-space geodesics and needs none.

So the difference between the two is the generative process and the source
distribution, not network capacity.

`position.py` keeps the original `sample_position_prior` unchanged and adds variants
alongside it (a `scale` argument, and an antigen-aware mode that was tried and did
not work — it raised clash rate from 25% to 38% and collapsed Fnat_H3 from 0.532 to
0.355). The failed variant is kept so the negative result stays reproducible.

## data_priors/

The prior needs two fitted artifacts, shipped here because they are small and the
method does not work without them.

| File | Used by | What it is |
|---|---|---|
| `rotation_bank.pt` | `rotation.py` | the empirical residue-frame distribution the `ramachandran_so3` mode samples from (3.4 MB) |
| `germline_marginal.pt`, `h3rel_germline_marginal.pt` | `sequence.py` | germline marginals, used only by sequence prior modes other than `mask` |

`ABFLOWMENT_PRIORS` overrides the location; the default is this directory.
