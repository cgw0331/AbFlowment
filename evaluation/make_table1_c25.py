#!/usr/bin/env python
"""The full 25-context main table. Columns and aggregation match the 15-context one.

The energy-column convention is unchanged: generation-only baselines and the
initialization ablation get dashes, and only the AbFlowment variants and the
optimization baselines carry numbers. The native reference is the per-context
median of the reference scores across all scoring runs.
"""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_SAMPLES = _os.environ.get('ABFLOWMENT_SAMPLES', '/home/jovyan/AbFlowment/samples_v5')
ABFLOWMENT_WORK = _os.environ.get('ABFLOWMENT_WORK', '/home/jovyan/AbFlowment/acm_sac')
import csv, glob, json, collections, statistics as st

S5 = ABFLOWMENT_SAMPLES
ALLOW = set(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
LO, HI, K = -200.0, 100.0, 10
DG_CSVS = [f'{S5}/c25_dG.csv', f'{S5}/c25_opt_dG.csv', f'{S5}/c25_afo_dG.csv',
           f'{S5}/traj25_dG.csv',
           # Top-up designs (sample 0010+) generated to reach ten valid dG values,
           # under the same protocol as AbFlow-Opt. See chain_topup25.sh.
           f'{S5}/c25_topup_dG.csv']

# (label, quality tag or None, energy tag or None).
# A bare None is a \midrule; ('BLOCK', title) is a block heading row.
# AbFlowment appears in all three blocks with the same measurements; its energies
# are shown only in block (c), where the comparison belongs.
ROWS = [
    ('BLOCK', '(a) Generative models'),
    ('DiffAb~\\cite{diffab}',            'DiffAb',        None),
    ('MEAN~\\cite{mean}$^{\\dagger}$',   'MEAN',          None),
    ('AbFlow-Design~\\cite{abflow}$^{\\dagger}$', 'AbFlowDesign', None),
    ('\\textbf{AbFlowment}',             'AbFlowment',    None),
    None,
    ('BLOCK', '(b) Stage-1 source ablation'),
    ('Uninformed source',                'Uninformed',    None),
    ('Rotation only',                    'RotationOnly',  None),
    ('Position only',                    'PositionOnly',  None),
    ('\\textbf{AbFlowment} (both)',      'AbFlowment',    None),
    None,
    ('BLOCK', '(c) Binding-energy alignment'),
    ('\\textbf{AbFlowment}',             'AbFlowment',    'AbFlowment_Base'),
    ('MEAN-opt~\\cite{mean}$^{\\dagger}$', 'MEANopt',     'MEANopt25'),
    ('AbFlow-Opt~\\cite{abflow}$^{\\ddagger}$', None,     'AbFlowOpt25'),
    ('\\textbf{AbFlowment-opt}',         'traj_30000', 'traj_30000'),
]
NCOL = 16

S = collections.defaultdict(lambda: collections.defaultdict(list))
import itertools
for r in itertools.chain(csv.DictReader(open(f'{S5}/struct_v2_q25.csv')),
                        csv.DictReader(open(f'{S5}/struct_v2_traj25.csv'))):
    if r['ctx'] not in ALLOW:
        continue
    for k in ('aar', 'caar', 'rmsd'):
        try:
            v = float(r[k])
            if v == v:
                S[r['model']][k].append(v)
        except (ValueError, KeyError):
            pass

Q = json.load(open(f'{S5}/quality_q25.json'))
Q.update(json.load(open(f'{S5}/quality_traj25.json')))


def fnat(tag):
    fv, h3 = [], []
    import os
    f1 = f'{S5}/fnat_v6_q25_{tag}.json'
    f2 = f'{S5}/fnat_v6_{tag}.json'
    for r in json.load(open(f1 if os.path.exists(f1) else f2)):
        if r['ctx'] in ALLOW:
            fv.append(float(r['fnat_all'])); h3.append(float(r['fnat_h3']))
    return st.mean(fv), st.mean(h3)


# ---- energies ----
des = collections.defaultdict(lambda: collections.defaultdict(list))
att = collections.defaultdict(collections.Counter)
ref = collections.defaultdict(list)
raw = collections.defaultdict(lambda: collections.defaultdict(list))
for path in DG_CSVS:
    try:
        rows = list(csv.DictReader(open(path)))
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
            att[m][c] += 1
            if g is not None and LO <= g <= HI:
                des[m][c].append(g)
NAT = {c: st.median(v) for c, v in ref.items()}


# For a model that loses designs at the graft step, those losses must count as
# attempts: dG-V is defined over the candidates *generated* to reach ten valid
# scores (paper, Section 4.2). The other models pass grafting at 100%, so they
# need no correction.
GRAFT_KEEP = {'AbFlowOpt25': 883 / 1238}


def energy(tag):
    pm, pmd, pb, dm, dmd, db = [], [], [], [], [], []
    nd = na = 0
    for c, v in des[tag].items():
        if not v:
            continue
        nd += len(v); na += att[tag][c]
        pm.append(st.mean(v)); pmd.append(st.median(v)); pb.append(min(v))
        dm.append(st.mean(v) - NAT[c]); dmd.append(st.median(v) - NAT[c])
        db.append(min(v) - NAT[c])
    f = lambda x: st.mean(x) if x else float('nan')
    na_eff = na / GRAFT_KEEP.get(tag, 1.0)
    return (f(pm), f(pmd), f(pb), f(dm), f(dmd), f(db),
            (nd / na_eff if na_eff else 0), len(pm))


# ---- per-column best value (Native / Ratio / sDiv excluded) ----
_q, _e = {}, {}
for it in ROWS:
    if it is None or it[0] == 'BLOCK':
        continue
    lab, qt, et = it
    if qt:
        g = lambda k: st.mean(S[qt][k]) if S[qt][k] else float('nan')
        fv, h3 = fnat(qt)
        _q[qt] = dict(aar=g('aar'), caar=g('caar'), rmsd=g('rmsd'), fv=fv, h3=h3,
                      f1=Q[qt]['f1_h3'])
    if et and et in des:
        e = energy(et)
        _e[et] = dict(mean=e[0], med=e[1], best=e[2], dmean=e[3], dmed=e[4],
                      dbest=e[5], dgv=e[6])
BEST = {}
for k, hi in (('aar', 1), ('caar', 1), ('rmsd', 0), ('fv', 1), ('h3', 1), ('f1', 1)):
    v = [d[k] for d in _q.values() if d[k] == d[k]]
    BEST[k] = max(v) if hi else min(v)
for k, hi in (('mean', 0), ('med', 0), ('best', 0), ('dmean', 0), ('dmed', 0),
              ('dbest', 0), ('dgv', 1)):
    v = [d[k] for d in _e.values() if d[k] == d[k]]
    BEST[k] = max(v) if hi else min(v)


def bf(x, key, fmt):
    t = fmt.format(x)
    return f'\\mathbf{{{t}}}' if abs(x - BEST[key]) < 1e-9 else t


W = 140
print('=' * W)
print(f'Table 1 - 25 screened contexts, 10 designs per context.  {len(NAT)} contexts with a native reference')
print('=' * W)
print(f"{'Model':<24}{'AAR':>7}{'CAAR':>7}{'RMSD':>7}{'FnatFv':>8}{'FnatH3':>8}{'F1H3':>7}{'Ratio':>7}{'sDiv':>7}"
      f"{'MeanDG':>9}{'MedDG':>9}{'Best10':>9}{'MeanDDG':>9}{'MedDDG':>9}"
      f"{'Best10DDG':>9}{'dG-V':>7}{'ctx':>5}")
print('-' * W)
nm, nmd = st.mean(NAT.values()), st.median(NAT.values())
print(f"{'Native (bound)':<24}{'--':>7}{'--':>7}{'--':>7}{'--':>8}{'--':>8}{'--':>7}{'--':>7}{'--':>7}"
      f"{nm:>9.2f}{nmd:>9.2f}{'--':>9}{0.0:>+9.2f}{0.0:>+9.2f}{'--':>7}{len(NAT):>5}")
tex = []
for item in ROWS:
    if item is None:
        print('-' * 20)
        tex.append('\\midrule')
        continue
    if item[0] == 'BLOCK':
        print(f'  [{item[1]}]')
        tex.append(f'\\multicolumn{{{NCOL}}}{{l}}{{\\emph{{{item[1]}}}}} \\\\')
        continue
    lab, qt, et = item
    plain = lab.split('~')[0].replace('\\textbf{', '').replace('}', '')
    if qt:
        g = lambda k: st.mean(S[qt][k]) if S[qt][k] else float('nan')
        fv, h3 = fnat(qt)
        q = Q[qt]
        qc = (f"{g('aar'):>7.3f}{g('caar'):>7.3f}{g('rmsd'):>7.2f}{fv:>8.3f}{h3:>8.3f}"
              f"{q['f1_h3']:>7.3f}{q['ratio']:>7.2f}{q['sdiv']:>7.2f}")
        _b = lambda x, k, f: (f"$\\mathbf{{{f.format(x)}}}$"
                              if abs(x - BEST[k]) < 1e-9 else f.format(x))
        qt_ = (f"& {_b(g('aar'),'aar','{:.3f}')} & {_b(g('caar'),'caar','{:.3f}')} "
               f"& {_b(g('rmsd'),'rmsd','{:.2f}')} & {_b(fv,'fv','{:.3f}')} "
               f"& {_b(h3,'h3','{:.3f}')} & {_b(q['f1_h3'],'f1','{:.3f}')} "
               f"& {q['ratio']:.2f} & {q['sdiv']:.2f}")
    else:
        qc = f"{'--':>7}{'--':>7}{'--':>7}{'--':>8}{'--':>8}{'--':>7}{'--':>7}{'--':>7}"
        qt_ = '& -- & -- & -- & -- & -- & -- & -- & --'
    if et and et in des:
        e = energy(et)
        ec = (f"{e[0]:>9.2f}{e[1]:>9.2f}{e[2]:>9.2f}{e[3]:>+9.2f}{e[4]:>+9.2f}"
              f"{e[5]:>+9.2f}{e[6]*100:>6.0f}%{e[7]:>5}")
        _m = lambda x, k, f: (f"$\\mathbf{{{f.format(x)}}}$"
                              if abs(x - BEST[k]) < 1e-9 else f"${f.format(x)}$")
        _dgv = ('$\\mathbf{%.0f}$' % (e[6] * 100)) if abs(e[6] - BEST['dgv']) < 1e-9 \
               else ('$%.0f$' % (e[6] * 100))
        et_ = (f"& {_m(e[0],'mean','{:.2f}')} & {_m(e[1],'med','{:.2f}')} "
               f"& {_m(e[2],'best','{:.2f}')} & {_m(e[3],'dmean','{:+.2f}')} "
               f"& {_m(e[4],'dmed','{:+.2f}')} & {_m(e[5],'dbest','{:+.2f}')} "
               f"& {_dgv}\\%")
    else:
        ec = f"{'--':>9}{'--':>9}{'--':>9}{'--':>9}{'--':>9}{'--':>9}{'--':>7}{'':>5}"
        et_ = '& -- & -- & -- & -- & -- & -- & --'
    print(f'{plain:<24}{qc}{ec}')
    tex.append(f'{lab}\n{qt_}\n{et_} \\\\')
print('=' * W)
open(ABFLOWMENT_WORK + '/paper_sac/table1_c25_rows.tex', 'w').write('\n'.join(tex) + '\n')
print('LaTeX rows: paper_sac/table1_c25_rows.tex')
