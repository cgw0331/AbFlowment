#!/bin/bash
# Top-up generation and scoring, to reach ten valid dG values per context.
#
# Why: AbFlow-Opt kept generating until it had ten valid scores, while the other
#      models stopped after ten generated designs and were left with nine (or
#      seven) in some contexts. This makes the protocol identical across models.
#      Designs outside the window still count toward dG-V.
# How: for each short (model, ctx) pair, draw ten more designs with seed 2027,
#      number them 0010-0019, and score all four models in one scoring run.
#      (FastRelax is stochastic, so runs must not be mixed.)
set -u
GENP=${ABFLOWMENT_CODE:-/home/jovyan/AbFlowment/nca_fmAb_prior/diffab_cohesive_embed}
FM=/home/jovyan/envs/fmab/bin/python
ROS=/home/jovyan/envs/rosetta/bin/python
A=/home/jovyan/acm_sac; S5=${ABFLOWMENT_SAMPLES:-/home/jovyan/samples_v5}
L=$A/logs_topup25; IDX=$A/clean25.idx
EXP=/home/jovyan/AbFlowment/logs_v5/export
AB=$GENP/logs_prior_ablation_v3
OUT=$S5/topup25
mkdir -p "$L" "$OUT"

declare -A CK=(
  [AbFlowment_Base]=$AB/prior_rot_pos_2026_06_22__11_06_05_prior_rot_pos/checkpoints/100000.pt
  [traj_10000]=$EXP/R3_10000.pt
  [traj_20000]=$EXP/R3_20000.pt
  [traj_30000]=$EXP/R3_30000.pt
)
# List of "model:ctx index" pairs (indices into clean25.idx)
PAIRS="AbFlowment_Base:12 AbFlowment_Base:19 AbFlowment_Base:22
       traj_10000:4 traj_10000:10 traj_10000:16
       traj_20000:16 traj_20000:19 traj_20000:24
       traj_30000:14 traj_30000:16 traj_30000:17 traj_30000:19"

cd "$GENP"
for M in "${!CK[@]}"; do
  T="topup_$M"
  sed -e "s|checkpoint: .*|checkpoint: ${CK[$M]}|" \
      -e "s|id_list_path: .*|id_list_path: $IDX|" \
      -e "s|  num_steps: .*|  num_steps: 200|" \
      -e "s|  solver: .*|  solver: rk4|" \
      -e "s|  seed: .*|  seed: 2027|" \
      configs/test/v3_eval/d19_Base.yml > "configs/test/v3_eval/$T.yml"
done
for P in $PAIRS; do
  M="${P%%:*}"; I="${P##*:}"
  echo "[$(date '+%F %T')] generate $M idx=$I"
  $FM design_testset.py "$I" -c "configs/test/v3_eval/topup_$M.yml" \
      -o "$OUT" -t "topup_$M" >> "$L/gen.log" 2>&1
done
echo "[$(date '+%F %T')] generation done"

# ---- staging: renumber H_CDR3 000N.pdb -> 001N.pdb so the indices continue ----
ST=$S5/_score_topup25; rm -rf "$ST"
for M in "${!CK[@]}"; do
  SRC="$OUT/topup_${M}_topup_${M}"
  [ -d "$SRC" ] || continue
  mkdir -p "$ST/$M/run"
  for d in "$SRC"/*/; do
    b=$(basename "$d"); tgt="$ST/$M/run/$b"
    mkdir -p "$tgt/H_CDR3"
    cp "$d/metadata.json" "$d/reference.pdb" "$tgt/" 2>/dev/null
    for f in "$d"/H_CDR3/0*.pdb; do
      [ -e "$f" ] || continue
      n=$(basename "$f" .pdb)
      cp "$f" "$tgt/H_CDR3/$(printf '%04d' $((10#$n + 10))).pdb"
    done
  done
  echo "  $M: $(ls "$ST/$M/run" 2>/dev/null | wc -l) ctx, $(find "$ST/$M/run" -name '0*.pdb' | wc -l) designs"
done

cd "$A"
echo "[$(date '+%F %T')] scoring start (four models, one run)"
$ROS relax_eval_v6.py --compare-root "$ST" \
    --models AbFlowment_Base traj_10000 traj_20000 traj_30000 \
    --workspace "$S5/_relax_topup25" --out-csv "$S5/c25_topup_dG.csv" \
    --n-jobs 20 --stage1-timeout 300 --max-iter 500 > "$L/score.log" 2>&1
echo "[$(date '+%F %T')] scoring done rc=$?"
