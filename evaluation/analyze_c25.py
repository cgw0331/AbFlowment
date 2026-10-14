#!/usr/bin/env python
"""Energy comparison over 25 contexts. The three models come from the same scoring
run, so they can be compared directly.

Native reference: each model scored the same native structure once inside this run,
so every context has three reference scores. We take their median as the common
reference. Designs are accepted exactly as in the paper: the first K=10 in sample
order that fall inside the dG window.
"""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_CODE     model and training code root
#   ABFLOWMENT_DATA     processed SAbDab data and benchmark files
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_CODE = _os.environ.get('ABFLOWMENT_CODE', '/home/jovyan/AbFlowment/nca_fmAb_prior/diffab_cohesive_embed')
ABFLOWMENT_SAMPLES = _os.environ.get('ABFLOWMENT_SAMPLES', '/home/jovyan/AbFlowment/samples_v5')
ABFLOWMENT_WORK = _os.environ.get('ABFLOWMENT_WORK', '/home/jovyan/AbFlowment/acm_sac')
import csv, json, collections, statistics as st, sys

CSV = ABFLOWMENT_SAMPLES + '/c25_dG.csv'
ALLOW = set(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
LO, HI, K = -200.0, 100.0, 10

des = collections.defaultdict(lambda: collections.defaultdict(list))  # model -> ctx -> [dG]
att = collections.defaultdict(lambda: collections.Counter())
ref = collections.defaultdict(list)                                   # ctx -> [dG]
raw = collections.defaultdict(lambda: collections.defaultdict(list))  # keep the sample order

for r in csv.DictReader(open(CSV)):
    c = r['ctx']
    if c not in ALLOW:
        continue
    try:
        g = float(r['relaxed_dG'])
    except (ValueError, TypeError, KeyError):
        g = None
    if r['sample'] == 'reference':
        if g is not None:
            ref[c].append(g)
        continue
    raw[r['model']][c].append((r['sample'], g))

for m in raw:
    for c, items in raw[m].items():
        for s, g in sorted(items):
            if len(des[m][c]) >= K:
                break
            att[m][c] += 1
            if g is not None and LO <= g <= HI:
                des[m][c].append(g)

nat = {c: st.median(v) for c, v in ref.items()}
print(f'{len(nat)} contexts, {len(des)} models')
print(f"\n{'model':<20}{'ctx':>4}{'designs':>8}{'dG-V':>7}"
      f"{'MeanDG':>9}{'MedDG':>9}{'Best10':>9}{'MeanDDG':>9}{'MedDDG':>9}")
print('-' * 81)
rows = {}
for m in sorted(des):
    pc_mean, pc_med, pc_best, pc_dmean, pc_dmed = [], [], [], [], []
    nd = na = 0
    for c, v in des[m].items():
        if not v:
            continue
        nd += len(v); na += att[m][c]
        pc_mean.append(st.mean(v)); pc_med.append(st.median(v)); pc_best.append(min(v))
        if c in nat:
            pc_dmean.append(st.mean(v) - nat[c]); pc_dmed.append(st.median(v) - nat[c])
    f = lambda x: st.mean(x) if x else float('nan')
    rows[m] = dict(mean=f(pc_mean), med=f(pc_med), best=f(pc_best),
                   dmean=f(pc_dmean), dmed=f(pc_dmed), dgv=nd / na if na else 0,
                   per_mean={c: st.mean(v) for c, v in des[m].items() if v},
                   per_best={c: min(v) for c, v in des[m].items() if v})
    r = rows[m]
    print(f"{m:<20}{len(pc_mean):>4}{nd:>5}{r['dgv']*100:>6.0f}%"
          f"{r['mean']:>9.2f}{r['med']:>9.2f}{r['best']:>9.2f}{r['dmean']:>+9.2f}{r['dmed']:>+9.2f}")
print(f"\n{'Native (common ref)':<20}{len(nat):>4}{'':>5}{'':>7}{st.mean(nat.values()):>9.2f}"
      f"{st.median(nat.values()):>9.2f}")

def paired(a, b, la, lb, key='per_mean'):
    A, B = rows[a][key], rows[b][key]
    ctx = sorted(set(A) & set(B))
    d = [A[c] - B[c] for c in ctx]
    win = sum(1 for x in d if x < 0)      # negative = a has the lower energy
    print(f'  {la} - {lb}: mean difference {st.mean(d):+7.2f} REU   {la} lower in {win}/{len(d)} contexts')

print('\n=== pairwise comparison (per-context mean dG, negative = the first model is better) ===')
for key, lbl in (('per_mean', 'per-context mean'), ('per_best', 'per-context best-10')):
    print(f'  [{lbl}]')
    if 'AbFlowment_opt' in rows and 'AbFlowment_Base' in rows:
        paired('AbFlowment_opt', 'AbFlowment_Base', 'opt', 'Base', key)
    if 'AbFlowment_opt' in rows and 'DiffAb' in rows:
        paired('AbFlowment_opt', 'DiffAb', 'opt', 'DiffAb', key)
    if 'AbFlowment_Base' in rows and 'DiffAb' in rows:
        paired('AbFlowment_Base', 'DiffAb', 'Base', 'DiffAb', key)
