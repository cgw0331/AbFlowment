#!/usr/bin/env python
"""Fnat is a recall. Computing precision and F1 alongside it separates a genuine
interface recovery from a free gain obtained by over-saturating contacts.

Fnat    = |native contacts and designed contacts| / |native contacts|   (recall)
Prec    = |native contacts and designed contacts| / |designed contacts|  (precision)
F1      = their harmonic mean

A design that makes more contacts than the native raises recall easily while
lowering precision, so the two together distinguish real interface recovery from
over-saturation.
"""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_CODE     model and training code root
#   ABFLOWMENT_DATA     processed SAbDab data and benchmark files
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_SAMPLES = _os.environ.get('ABFLOWMENT_SAMPLES', '/home/jovyan/AbFlowment/samples_v5')
ABFLOWMENT_WORK = _os.environ.get('ABFLOWMENT_WORK', '/home/jovyan/AbFlowment/acm_sac')
import glob, json, os, statistics as st, sys
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # metric modules in this folder
from fnat_v6 import heavy_atoms, contact_pairs, FV_MAX_RESSEQ, _P

S5 = ABFLOWMENT_SAMPLES + ''
CLEAN = set(json.load(open(ABFLOWMENT_WORK + '/subsets_h3dup_20261007.json'))['clean'])


def one(ref_pdb, gen_pdb, h3c, lo, hi, ag, ab):
    try:
        R = _P.get_structure('r', ref_pdb)[0]
        G = _P.get_structure('g', gen_pdb)[0]
    except Exception:
        return None

    def split(m):
        A, B = [], []
        for ch in m:
            if ch.id in ag:
                B.extend(ch)
            elif ch.id in ab:
                A.extend(r for r in ch if r.id[1] <= FV_MAX_RESSEQ)
        return A, B
    ra, rb = split(R)
    ga, gb = split(G)
    if not (ra and rb and ga and gb):
        return None
    nat = contact_pairs(*heavy_atoms(ra), *heavy_atoms(rb))
    des = contact_pairs(*heavy_atoms(ga), *heavy_atoms(gb))
    if not nat or not des:
        return None
    ish3 = lambda p: p[0][0] == h3c and lo <= p[0][1] <= hi
    nh, dh = {p for p in nat if ish3(p)}, {p for p in des if ish3(p)}
    out = {'rec': len(nat & des) / len(nat), 'prec': len(nat & des) / len(des),
           'n_nat': len(nat), 'n_des': len(des)}
    if nh and dh:
        out.update(rec_h3=len(nh & dh) / len(nh), prec_h3=len(nh & dh) / len(dh),
                   nh=len(nh), dh=len(dh))
    return out


def main():
    models = sys.argv[1:] or ['DiffAb', 'MEAN10', 'AbFlowDesign_fixed',
                              'Plain', 'RotInit', 'PosInit', 'Base', 'rabd35_R3_R3']
    print(f"{'model':<22}{'Fnat_Fv':>9}{'Prec_Fv':>9}{'F1_Fv':>8}"
          f"{'Fnat_H3':>9}{'Prec_H3':>9}{'F1_H3':>8}{'ratio':>8}")
    print('-' * 73)
    for m in models:
        acc = []
        roots = sorted(glob.glob(os.path.join(S5, '_relax_rabd35', m, '*')))
        if not roots:
            roots = sorted(glob.glob(os.path.join(S5, '_stage_v2', m, 'run', '*')))
        if not roots:
            roots = sorted(glob.glob(os.path.join(S5, 'geoab10', m, 'run', '*')))
        for d in roots:
            mp0 = os.path.join(d, 'metadata.json')
            ctx = (json.load(open(mp0))['identifier'] if os.path.exists(mp0)
                   else os.path.basename(d))
            if ctx not in CLEAN:
                continue
            ref = os.path.join(d, 'reference.pdb')
            ab = set(ctx.split('_')[1] + ctx.split('_')[2])
            ag = set(''.join(ctx.split('_')[3:]))
            mp = glob.glob(os.path.join(S5, 'rabd35', '**', '*_' + ctx + '_*', 'metadata.json'),
                           recursive=True)
            if not mp:
                continue
            M = json.load(open(mp[0]))
            it = next(x for x in M['items'] if x.get('tag') == 'H_CDR3')
            h3c, lo, hi = it['residue_first'][0], it['residue_first'][1], it['residue_last'][1]
            per = []
            cand = sorted(glob.glob(os.path.join(d, '0*.pdb')))
            if not cand:
                cand = sorted(glob.glob(os.path.join(d, 'H_CDR3', '*.pdb')))
            for f in cand:
                if '_openmm' in f or '_rosetta' in f:
                    continue
                if os.path.basename(f).upper().startswith('REF'):
                    continue
                r = one(ref, f, h3c, lo, hi, ag, ab)
                if r:
                    per.append(r)
            if per:
                acc.append({k: st.mean(x[k] for x in per if k in x)
                            for k in ('rec', 'prec', 'n_nat', 'n_des')} |
                           {k: st.mean(x[k] for x in per if k in x)
                            for k in ('rec_h3', 'prec_h3', 'nh', 'dh')
                            if any(k in x for x in per)})
        if not acc:
            print(f"{m:<22}  (no data)")
            continue
        g = lambda k: st.mean(a[k] for a in acc if k in a) if any(k in a for a in acc) else float('nan')
        f1 = lambda p, r: 2 * p * r / (p + r) if (p + r) else float('nan')
        print(f"{m:<22}{g('rec'):>9.3f}{g('prec'):>9.3f}{f1(g('prec'), g('rec')):>8.3f}"
              f"{g('rec_h3'):>9.3f}{g('prec_h3'):>9.3f}{f1(g('prec_h3'), g('rec_h3')):>8.3f}"
              f"{g('n_des')/g('n_nat'):>8.2f}")
    print()
    print('ratio = designed contact count / native contact count (1.0 matches the native, >1 over-saturates)')
    print('Computed on the raw designs, before relaxation - the same condition as Fnat.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
