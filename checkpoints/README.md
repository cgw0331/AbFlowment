# Checkpoints

| File | Stage | Size | What it is |
|---|---|---|---|
| `stage1.pt` | 1 | 46 MB | **AbFlowment.** `stage1/configs/prior_rot_pos.yml` at step 100000. |
| `stage2_30k.pt` | 2 | 16 MB | **AbFlowment-opt.** `stage2/configs/R3.yml` at step 30000, exported with `stage2/export_ckpt.py`. |

These are the two models reported in the paper. Both are plain `torch.save`
dictionaries; `stage1.pt` additionally carries the optimizer and scheduler state it
was saved with.

```python
import torch
ck = torch.load('stage1.pt', map_location='cpu', weights_only=False)
sorted(ck)                                              # config, iteration, model, optimizer, ...
ck['config'].model.flow_matching.position_prior_mode    # 'anchor'
ck['config'].model.flow_matching.rotation_prior_mode    # 'ramachandran_so3'
sum(v.numel() for v in ck['model'].values()) / 1e6      # 3.974 M
torch.load('stage2_30k.pt', map_location='cpu', weights_only=False)['iteration']  # 30000
```

Both report `model.type: fmab`, the development name. See the **Naming** section of
the top-level README: the registry keeps `fmab` as an alias, so they load unchanged.

## Loading for sampling

Point a sampling config at the file:

```yaml
model:
  checkpoint: /path/to/stage1.pt
```

`sampling/configs/clean25_abflowment.yml` and `clean25_abflowment_opt.yml` already
do this with repo-relative paths.

A **raw** Stage-2 checkpoint (straight out of `train_rr_nca.py`) does not carry the
base model config and fails at sampling time with
`'EasyDict' object has no attribute 'type'`. Run `stage2/export_ckpt.py` first.
`stage2_30k.pt` here is already exported.

## Why 30k and not a later step

Table 2 reports the alignment trajectory at 0 / 10k / 20k / 30k. Mean ΔG falls
monotonically across those four points and 30k is the lowest, so 30k is the
checkpoint reported as AbFlowment-opt everywhere in the paper.

Only 30k is shipped, to keep the repository small. The intermediate steps are
reproducible from `stage2/configs/R3.yml`, which saves often enough to recover them;
`evaluation/make_table_traj25.py` is what turns those checkpoints' scored designs
into Table 2.
