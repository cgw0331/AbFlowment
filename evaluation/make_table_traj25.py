#!/usr/bin/env python
"""Alignment trajectory table (25 contexts). 0 is the Stage-1 generator and 30k is
the reported aligned model. The native reference is the same pooled per-context
median used by the main table, so the ddG values of the two tables agree."""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_SAMPLES = _os.environ.get('ABFLOWMENT_SAMPLES', '/home/jovyan/AbFlowment/samples_v5')
ABFLOWMENT_WORK = _os.environ.get('ABFLOWMENT_WORK', '/home/jovyan/AbFlowment/acm_sac')
import csv, json, collections, statistics as st

S5 = ABFLOWMENT_SAMPLES
ALLOW = set(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
LO, HI, K = -200.0, 100.0, 10
CSVS = [f'{S5}/c25_dG.csv', f'{S5}/c25_opt_dG.csv', f'{S5}/c25_afo_dG.csv',
        f'{S5}/traj25_dG.csv',
        # Top-up designs (sample 0010+) generated to reach ten valid dG values,
        # under the same protocol as AbFlow-Opt. See chain_topup25.sh.
        f'{S5}/c25_topup_dG.csv']
ROWS = [('$0$', 'AbFlowment_Base'), ('$10$k', 'traj_10000'), ('$20$k', 'traj_20000'),
        ('$30$k', 'traj_30000')]

des = collections.defaultdict(lambda: collections.defaultdict(list))
ref = collections.defaultdict(list)
raw = collections.defaultdict(lambda: collections.defaultdict(list))
for p in CSVS:
    try:
        rows = list(csv.DictReader(open(p)))
    except FileNotFoundError:
        continue
    for r in rows:
        if r['ctx'] not in ALLOW:
            continue
        try:
            g = float(r['relaxed_dG'])
        except (ValueError, TypeError, KeyError):
            g = None
        if r['sample'] == 'reference':
            if g is not None:
                ref[r['ctx']].append(g)
        else:
            raw[r['model']][r['ctx']].append((r['sample'], g))
for m in raw:
    for c, items in raw[m].items():
        for s, g in sorted(items):
            if len(des[m][c]) >= K:
                break
            if g is not None and LO <= g <= HI:
                des[m][c].append(g)
NAT = {c: st.median(v) for c, v in ref.items()}


def agg(tag):
    pm, pmd, pb = [], [], []
    dm, dmd, db = [], [], []
    for c, v in des[tag].items():
        if not v:
            continue
        pm.append(st.mean(v)); pmd.append(st.median(v)); pb.append(min(v))
        dm.append(st.mean(v) - NAT[c]); dmd.append(st.median(v) - NAT[c]); db.append(min(v) - NAT[c])
    f = lambda x: st.mean(x) if x else float('nan')
    return f(pm), f(pmd), f(pb), f(dm), f(dmd), f(db), len(pm)


print('=' * 92)
print(f'alignment trajectory - 25 screened contexts, {len(NAT)} contexts with a native reference')
print('=' * 92)
print(f"{'iters':<8}{'MeanDG':>10}{'MedDG':>10}{'Best10':>10}"
      f"{'MeanDDG':>10}{'MedDDG':>10}{'Best10DDG':>11}{'ctx':>5}")
print('-' * 92)
nm, nmd = st.mean(NAT.values()), st.median(NAT.values())
print(f"{'Native':<8}{nm:>10.2f}{nmd:>10.2f}{'--':>10}{0.0:>+10.2f}{0.0:>+10.2f}{'--':>11}{len(NAT):>5}")
tex = [f'Native & ${nm:.2f}$ & ${nmd:.2f}$ & -- & $0.00$ & $0.00$ & -- \\\\', '\\midrule']
vals = {}
for lab, tag in ROWS:
    if tag not in des:
        print(f'  {lab}: no data'); continue
    e = agg(tag); vals[lab] = e
    plain = lab.replace('$', '')
    print(f'{plain:<8}{e[0]:>10.2f}{e[1]:>10.2f}{e[2]:>10.2f}'
          f'{e[3]:>+10.2f}{e[4]:>+10.2f}{e[5]:>+11.2f}{e[6]:>5}')
best = {i: min(v[i] for v in vals.values()) for i in range(6)}
for lab, _ in ROWS:
    if lab not in vals:
        continue
    e = vals[lab]
    f = lambda i, fmt: (f'$\\mathbf{{{fmt.format(e[i])}}}$'
                        if abs(e[i] - best[i]) < 1e-9 else f'${fmt.format(e[i])}$')
    tex.append(f"{lab} & {f(0,'{:.2f}')} & {f(1,'{:.2f}')} & {f(2,'{:.2f}')} & "
               f"{f(3,'{:+.2f}')} & {f(4,'{:+.2f}')} & {f(5,'{:+.2f}')} \\\\")
print('=' * 92)
open(ABFLOWMENT_WORK + '/paper_sac/table_traj25_rows.tex', 'w').write('\n'.join(tex) + '\n')
print('LaTeX rows: paper_sac/table_traj25_rows.tex')
