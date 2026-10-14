# Evaluation

Computes the contact, sequence and diversity metrics, then emits the paper tables.
Everything here runs on the 25 screened contexts (`splits/clean25.idx`).

## The three paper tables

```bash
conda activate fmab
python make_table1_c25.py        # Table 1  generation quality + binding energy, 10 model rows
python make_table_traj25.py      # Table 2  energy along alignment training (0 / 10k / 20k / 30k)
python make_speed_table25.py     # Table 3  sampling cost and quality (Euler / RK4 / DiffAb)
```

Each prints the table and writes the LaTeX rows under `$ABFLOWMENT_WORK/paper_sac/`.
They read the scored designs; they do not re-score anything. Run `sampling/` and
`scoring/` first, or point `ABFLOWMENT_SAMPLES` at an existing output tree.

The quality columns come from JSON caches that these build:

```bash
python quality_q25.py        # -> quality_q25.json      (Table 1 rows)
python quality_traj25.py     # -> quality_traj25.json   (the alignment checkpoints)
python quality_sweep25.py    # -> the solver/step sweep (Table 3)
python ratio_h3_q25.py       # -> ratio_h3_q25.json     (the Ratio column)
```

**Ratio comes from `ratio_h3_q25.py`, not from `quality_q25.py`.** The `ratio`
field inside `quality_q25.json` counts contact pairs over the whole Fv
interface; because every model receives the same fixed framework, the contacts
outside CDR-H3 are identical in the native and the design, which pulls that
number toward one and compresses the differences between models. The paper
reports the CDR-H3-only ratio, which `ratio_h3_q25.py` computes by averaging the
native and designed H3 contact-pair counts per context and dividing. It walks
the same three output trees (`_q25all`, `_qtraj`, `sweep25/_fix`), so one run
covers every table.

## Metric scripts

| Script | Produces |
|---|---|
| `fnat_v6.py` | Fnat_Fv and Fnat_H3 per design → `fnat_v6_<label>.json` |
| `fnat_precision_20261007.py` | contact precision and F1 (the recall-only view is misleading on its own) |
| `ratio_h3_q25.py` | the CDR-H3 contact ratio reported in the tables |
| `evaluate_all_in_one_v2.py` | AAR, CAAR, RMSD, TM-score per design → `struct_v2_*.csv` |
| `analyze_c25.py` | per-context breakdown behind the aggregate rows |

## Staging the baselines

The baselines do not emit structures in the layout the metric scripts expect, and
two of them do not emit a fixed-framework CDR-H3 at all.

| Script | What it fixes |
|---|---|
| `graft_model.py` | transplants a design's CDR-H3 into our native framework by per-chain Kabsch |
| `restage_baselines.py` | lays out MEAN / dyMEAN / AbFlow output as `<ctx>/<index>.pdb` |
| `restage_abflow.py` | AbFlow chain remap + conditional C-terminal trim (see below) |
| `restore_abflow.py` | the earlier version: IMGT→Chothia renumbering plus framework alignment |

**AbFlow-Design needs both fixes or it is understated.** AbFlow renames chains
(`3rkd_H_L_A` → `B,C,D`) and appends one heavy-chain residue past the native
C-terminus. `restage_abflow.py` matches chains by 3-mer Jaccard against the native
and trims that residue only where it is present. On the 15 contexts of the earlier
draft, AbFlow-Design scored Fnat_Fv/Fnat_H3 0.668/0.345 without this and 0.807/0.426
with it — the fix moves the baseline *up*, so the earlier draft understated it.
Table 1 reports 0.814/0.441 on the current 25 contexts.

The reason the transplant is needed at all: AbFlow writes each antibody chain in its
own local frame while leaving the antigen on native coordinates. Measured per chain,
the heavy chain sits 19–52 Å from the native and the light chain 17–34 Å, and the two
offsets differ, so `graft_model.py --per-chain` solves one rigid transform per chain
rather than one for H+L together.

## Definitions that are easy to get wrong

- A **contact** is a residue pair whose minimum heavy-atom distance is ≤ 5 Å (CAPRI).
- **Fnat is a recall.** A design that simply makes more contacts raises it for free,
  which is why precision, F1 and the contact ratio are reported beside it.
- The **contact ratio** is a ratio, not a fraction: 1 means the design makes as many
  interface contacts as the native, and above 1 means more. AbFlowment's 1.06 is the
  latter.
- **sDiv** is the mean pairwise CDR-H3 Cα RMSD *among a context's own designs*,
  without superposition. It measures sampler spread, not similarity to the native —
  that is the RMSD column. A model can therefore have sDiv 0 and nonzero RMSD; MEAN
  does, because it resamples only the sequence and reuses one backbone.
- A design that makes **no** native H3 contact has recall 0, not an undefined value.
  Dropping those inflates the mean; the contact scripts count them as 0.
- **dG-V counts generated candidates, not scored ones.** A model that loses designs
  at the staging step has those losses in the denominator. For AbFlow-Opt that is the
  difference between 94% and the reported 67%.

## The selection rule, and why it matters

Quality and energy must be computed on **the same designs**, or the `k` column is a
fiction. The rule used everywhere:

> For each (model, context), walk the designs in sample-index order and keep the
> first ten that yield a valid ΔG. Every metric uses exactly that set. The number of
> designs examined to reach ten is the denominator of dG-V.

Selection is by index, never by score. Before this rule was enforced, quality came
from the first ten by index while energy came from the first ten *valid* ones — for
AbFlow-Opt the two sets overlapped by only 67%.

Every model reaches ten valid scores in every context. Where the first ten generated
designs did not get there, `topup_to_ten_valid.sh` generated more (same settings, a
different seed, numbered from 0010) and scored all four models in one run. The designs
that were replaced did not fail the pipeline — they scored outside the ΔG window — and
they stay in the dG-V denominator.

## AbFlow-Opt is reported on energy only

It regenerates the whole Fv and its output does not preserve Chothia insertion codes.
After the transplant, the residue correspondence with the native is undefined for 30%
of its designs — RMSD reaches 330 Å where the whole Fv is 40 Å across, and the
contact keys `(resseq, icode)` no longer line up, so Fnat is contaminated too. ΔG is
computed by Rosetta over the whole complex, chain by chain, and is unaffected by
numbering, so it is reported.
