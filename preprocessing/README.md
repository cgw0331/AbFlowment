# Preprocessing

Turns SAbDab into the processed tensors the model trains on, and derives the two
evaluation splits.

## What you need to obtain yourself

The structural database is not in this repository.

| Item | Where |
|---|---|
| `sabdab_summary_all.tsv` | SAbDab download page |
| `all_structures/chothia/` | SAbDab, Chothia-numbered PDB files |

Place them under a `data/` directory and point the configs at it. The dataset class
(`src/abflowment/datasets/sabdab.py`) builds `data/processed/` on first use: it parses
each entry, extracts the Fv and the antigen, and caches residue-level tensors.

## Clustering and the training split

`sabdab.py` assigns every entry to a sequence cluster
(`data/processed/cluster_result_cluster.tsv`, produced with MMseqs2 over CDR
sequences) and holds out whole clusters whose antigen name matches `TEST_ANTIGENS`.
That list is defined in `sabdab.py` itself. Entries listed in
`splits/RAbD58_exclude.json` are removed on top of that, at the level of the PDB
entry, so every chain permutation of an excluded structure is also gone.

## Duplicate screening — `derive_h3_dup_subsets.py`

PDB-level exclusion is not enough. The same antibody is often deposited under several
PDB identifiers, and those entries carry the identical CDR-H3 sequence. Filtering by
PDB id leaves that overlap in place.

```bash
python derive_h3_dup_subsets.py
# → subsets_h3dup_rabd58.json  { "clean": [...25 ids...], "dup": [...33 ids...] }
# → rabd_clean25.json, clean25.idx   (the two forms the downstream scripts read)
```

The script reconstructs the Stage-1 training split exactly as the dataset class would
(same cluster hold-out, same exclusion file), then looks up each evaluation context's
native CDR-H3 string in it. A context is **dup** if any training entry under a
*different* PDB id carries that exact loop.

Result on the 58 contexts that survive structural preprocessing: 33 dup, 25 clean.
Everything in the paper is reported on those 25. Two examples of what the screen
catches: the trastuzumab loop `WGGDGFYAMDY` (`1n8z_B_A_C`) appears in 38 further
training records across 29 other PDB entries, and `PLYDYYAMDY` (`3nid_H_L_AD`) in 81
records across 45 entries.

`--base rabd35` reproduces the earlier draft's 35 → 15 split; `clean15 ⊂ clean25`.
See `../splits/README.md` for the full chain from the 60-complex benchmark.

## Output consumed downstream

| File | Used by |
|---|---|
| `data/processed/` | stage1, stage2 |
| `splits/subsets_h3dup_rabd58.json`, `splits/rabd_clean25.json` | evaluation |
| `splits/clean25.idx` | sampling configs (`id_list_path`) |
