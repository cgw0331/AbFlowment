#!/usr/bin/env python
"""Recompute Ratio over CDR-H3 contacts only (quality_q25.py reports it over the full Fv).

Same traversal and aggregation as quality_q25.py / quality_traj25.py /
quality_sweep25.py, but it averages nh (native H3 contact pairs) and dh
(designed H3 contact pairs) per context and takes their ratio.  This is the
Ratio column reported in the paper.
"""
import glob, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fnat_precision_20261007 import one

S5 = '/home/jovyan/AbFlowment/samples_v5'
CLEAN = set(json.load(open('/home/jovyan/AbFlowment/acm_sac/rabd_clean25.json')))
K = 10
ROOTS = [f'{S5}/_q25all', f'{S5}/_qtraj', f'{S5}/sweep25/_fix']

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

out = {}
for ROOT in ROOTS:
    if not os.path.isdir(ROOT):
        print('skip', ROOT); continue
    for tag in sorted(os.listdir(ROOT)):
        d0 = os.path.join(ROOT, tag)
        if not os.path.isdir(d0) or tag == '_fix':
            continue
        acc = []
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
            
            
            rr = one(ref, ref, h3c, lo, hi, ag, ab)
            if not rr or 'nh' not in rr:
                continue
            nh_ctx = float(rr['nh'])
            dhs = []
            for f in sorted(glob.glob(os.path.join(d, 'H_CDR3', '0*.pdb')))[:K]:
                r = one(ref, f, h3c, lo, hi, ag, ab)
                if not r:
                    continue
                dhs.append(float(r.get('dh', 0.0)))   
            if dhs:
                acc.append({'nh': nh_ctx, 'dh': st.mean(dhs)})
        if not acc:
            print(f'{tag:34s} no data', flush=True); continue
        nh = st.mean(a['nh'] for a in acc); dh = st.mean(a['dh'] for a in acc)
        out[tag] = {'n_ctx': len(acc), 'nh': nh, 'dh': dh, 'ratio_h3': dh / nh}
        print(f'{tag:34s} ctx {len(acc):2d}  nh {nh:5.1f}  dh {dh:5.1f}  ratio_H3 {dh/nh:.2f}', flush=True)
json.dump(out, open(f'{S5}/ratio_h3_q25.json', 'w'), indent=1)
print('\nsaved:', f'{S5}/ratio_h3_q25.json')
