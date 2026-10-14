# Evaluation splits

| File | Contents |
|---|---|
| `clean25.idx` | **the 25 evaluation contexts**, one per line (consumed as `id_list_path`) |
| `rabd_clean25.json` | the same 25 ids as a JSON list (consumed by the evaluation scripts) |
| `subsets_h3dup_rabd58.json` | the full derivation: `clean` (25), `dup` (33), and per-context duplicate evidence |
| `RAbD58_exclude.json` | `{"entry_ids": [...58], "pdb_ids": [...58]}` — removed from Stage-1 training and from the Stage-2 pool. `entry_ids` *is* the 58-context list. |
| `clean15.idx` | superseded. The 15-context set of an earlier draft; `clean15 ⊂ clean25`. |
| `subsets_h3dup_20261007.json` | superseded. The same derivation run on the 35-context set. |
| `diffab19.idx` | superseded. A second split that the current paper does not use. |

## How the 25 contexts are derived

```
RAbD benchmark                                           60 complexes
  └─ structural preprocessing: every chain of the SAbDab
     antigen annotation must be type `protein`
     (2 complexes have a peptide antigen)                58
       └─ CDR-H3 duplicate screen against the Stage-1
          training split                                 25
```

Regenerate both steps' output with:

```bash
conda activate fmab
python ../preprocessing/derive_h3_dup_subsets.py          # 58 -> 25  (writes the three files above)
python ../preprocessing/derive_h3_dup_subsets.py --base rabd35   # the superseded 35 -> 15
```

The script reconstructs the actual Stage-1 train split (cluster split + the RAbD58
exclusion) and reports a reconstructed split of 9,508 entries, then `clean 25 / dup 33`.

### Why the first step is not ours to choose

The peptide-antigen condition belongs to the shared DiffAb preprocessing, so it
applies to every compared model, not only to AbFlowment.

### Why the second step is needed at all

Excluding a PDB entry does not remove its loop from training, because the same
antibody is deposited many times under different identifiers. `1n8z` is
trastuzumab/HER2: excluding `1n8z` leaves 29 other PDB entries with the identical
CDR-H3 `WGGDGFYAMDY` in the training split, so the model still sees that loop 38
times. A cluster split does not catch this either — only 5 antigens are designated
test antigens, which yields 10 test-relevant clusters.

So we compare each benchmark context's **native CDR-H3 string** against the whole
reconstructed training split and drop the context if the string occurs under any
other PDB identifier. 33 of the 58 are dropped.

## What the 25 contexts are clean against

| | H3 duplicate under another PDB id? |
|---|---|
| Stage-1 training split (9,508 records / 5,039 entries) | 0 / 25 |
| Stage-2 candidate pool (2,950 contexts / 1,962 entries) | 0 / 25 |

Neither stage contains any of the 58 entries themselves, and after the screen
neither contains any of the 25 contexts' loops under a different entry.
The `stage2_pool_dup` field of `subsets_h3dup_rabd58.json` holds the pool-side check;
all 20 of its hits fall in the dropped 33.

## The compared models

MEAN, dyMEAN and AbFlow use RAbD as their evaluation benchmark, so none of the 58
entries is in their training data. DiffAb was retrained here on the same split with
the same 58 entries excluded, so the comparison is on equal footing.
