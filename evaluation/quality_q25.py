#!/usr/bin/env python
"""Compute F1, contact ratio and sDiv for the 25-context quality table.

Fnat comes from fnat_v6_q25_*.json and AAR/CAAR/RMSD from struct_v2_q25.csv;
this script adds the contact precision/F1, the contact ratio and sDiv that
those caches do not hold. Writes quality_q25.json.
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
import glob, json, os, statistics as st, sys
import numpy as np
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # metric modules in this folder
from fnat_precision_20261007 import one

S5 = ABFLOWMENT_SAMPLES
CLEAN = set(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
K = 10
ROOT = f'{S5}/_q25all'

H3 = {}
for mp in glob.glob(os.path.join(S5, 'rabd35', '**', 'metadata.json'), recursive=True):
    try:
        M = json.load(open(mp))
    except Exception:
        continue
    i = M.get('identifier')
    if i in CLEAN and i not in H3:
        it = next((x for x in M.get('items', []) if x.get('tag') == 'H_CDR3'), None)
        if it:
            H3[i] = (it['residue_first'][0], it['residue_first'][1], it['residue_last'][1])


def ca(path, ch, lo, hi):
    out = []
    try:
        fh = open(path)
    except OSError:
        return None
    for ln in fh:
        if not ln.startswith('ATOM  ') or ln[21] != ch or ln[12:16].strip() != 'CA':
            continue
        try:
            rs = int(ln[22:26])
        except ValueError:
            continue
        if lo <= rs <= hi:
            try:
                out.append(((rs, ln[26]), (float(ln[30:38]), float(ln[38:46]), float(ln[46:54]))))
            except ValueError:
                continue
    fh.close()
    out.sort()
    return np.array([c for _, c in out], float) if out else None


out = {}
for tag in sorted(os.listdir(ROOT)):
    d0 = os.path.join(ROOT, tag)
    if not os.path.isdir(d0) or tag == '_fix':
        continue
    acc, sdiv = [], []
    for d in sorted(glob.glob(os.path.join(d0, 'run', '*'))):
        mp = os.path.join(d, 'metadata.json')
        if not os.path.exists(mp):
            continue
        ctx = json.load(open(mp))['identifier']
        if ctx not in CLEAN or ctx not in H3:
            continue
        ref = os.path.join(d, 'reference.pdb')
        ab = set(ctx.split('_')[1] + ctx.split('_')[2])
        ag = set(''.join(ctx.split('_')[3:]))
        h3c, lo, hi = H3[ctx]
        cand = sorted(glob.glob(os.path.join(d, 'H_CDR3', '0*.pdb')))[:K]
        per = []
        for f in cand:
            r = one(ref, f, h3c, lo, hi, ag, ab)
            if not r:
                continue
            if 'rec_h3' not in r:
                r.update(rec_h3=0.0, prec_h3=0.0, nh=float('nan'), dh=0.0)
            per.append(r)
        if per:
            acc.append({k: st.mean(x[k] for x in per if k in x)
                        for k in ('rec', 'prec', 'n_nat', 'n_des', 'rec_h3', 'prec_h3')})
        X = [ca(f, h3c, lo, hi) for f in cand]
        X = [x for x in X if x is not None and len(x)]
        if len(X) >= 2:
            n = min(len(x) for x in X)
            X = [x[:n] for x in X]
            sdiv.append(st.mean(float(np.sqrt(((X[i] - X[j]) ** 2).sum(1).mean()))
                                for i in range(len(X)) for j in range(i + 1, len(X))))
    if not acc:
        print(f'{tag:34s} no data', flush=True)
        continue
    g = lambda k: st.mean(a[k] for a in acc)
    f1 = lambda p, r: 2 * p * r / (p + r) if (p + r) else float('nan')
    out[tag] = {'n_ctx': len(acc), 'fnat_fv': g('rec'), 'fnat_h3': g('rec_h3'),
                # NOTE: this 'ratio' is over the full Fv interface. The paper's
                # Ratio column is the CDR-H3-only ratio -- see ratio_h3_q25.py.
                'f1_h3': f1(g('prec_h3'), g('rec_h3')), 'ratio': g('n_des') / g('n_nat'),
                'sdiv': st.mean(sdiv) if sdiv else None}
    o = out[tag]
    print(f"{tag:34s} ctx {o['n_ctx']:2d}  Fnat_H3 {o['fnat_h3']:.3f}  F1 {o['f1_h3']:.3f}  "
          f"Ratio {o['ratio']:.2f}  sDiv {o['sdiv']:.2f}", flush=True)
json.dump(out, open(f'{S5}/quality_q25.json', 'w'), indent=1)
print('\nsaved:', f'{S5}/quality_q25.json')
