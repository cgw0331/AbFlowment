#!/usr/bin/env python
"""Fnat, reimplemented.

Problems with the earlier implementation:
  - the paper states "heavy-atom distance <= 5A" but the code used CA-CA 5A
  - CA-CA 5A is far too strict: only 1-6 contacts per context, collapsing the
    denominator
  - it compared the whole antibody against the antigen, so the fixed-framework
    contacts (about 76%) were preserved for free

This version uses the CAPRI convention, heavy-atom 5A, and reports both
  Fnat_all : whole antibody-antigen (the heavy-atom version of the old definition)
  Fnat_H3  : H3-antigen contacts only (what the design actually affects)
"""
import os, json, sys, warnings, argparse
import numpy as np
warnings.filterwarnings('ignore')
from Bio.PDB import PDBParser

_P = PDBParser(QUIET=True)


def is_standard(r):
    """Standard amino-acid residues only (HETATM, water, glycans and ligands dropped).

    Pipelines differed in whether reference.pdb kept its HETATM records: ours
    stripped them while the baselines (mean/geoab/abflow) kept them, so the same
    context gave 62 versus 172 native contacts and Fnat was not comparable.
    Restricting both sides to standard residues makes them agree.
    """
    return r.id[0] == ' '


def heavy_atoms(residues):
    """(chain, resseq) -> heavy atom coords, standard amino acids only."""
    keys, coords = [], []
    for r in residues:
        if not is_standard(r):
            continue
        for a in r:
            el = a.element.strip().upper() if a.element else a.get_name()[0]
            if el == 'H':
                continue
            # The insertion code is part of the key. Without it, Chothia 100/100A/100B
            # collapse into one key, shrinking the H3 denominator and inflating Fnat_H3
            # (28 of 35 contexts carry insertion codes).
            keys.append((r.get_parent().id, r.id[1], r.id[2]))
            coords.append(a.coord)
    return keys, (np.asarray(coords) if coords else np.zeros((0, 3)))


def contact_pairs(keys_a, xyz_a, keys_b, xyz_b, cutoff=5.0, block=4000):
    """residue-pair set with min heavy-atom distance <= cutoff"""
    if len(xyz_a) == 0 or len(xyz_b) == 0:
        return set()
    out = set()
    c2 = cutoff ** 2
    for s in range(0, len(xyz_a), block):
        sub = xyz_a[s:s + block]
        d2 = ((sub[:, None, :] - xyz_b[None, :, :]) ** 2).sum(-1)
        ii, jj = np.nonzero(d2 <= c2)
        for i, j in zip(ii, jj):
            out.add((keys_a[s + i], keys_b[j]))
    return out


FV_MAX_RESSEQ = 113   # Chothia variable-domain limit; the constant domains (CH1/CL)
                      # are excluded because pipelines differ in keeping them.


def fnat_for_case(ref_pdb, gen_pdb, h3_chain, lo, hi, ag_chains, cutoff=5.0, ab_chains=None):
    """returns dict(fnat_all, fnat_h3, n_all, n_h3)"""
    try:
        ref = _P.get_structure('r', ref_pdb)[0]
        gen = _P.get_structure('g', gen_pdb)[0]
    except Exception:
        return None

    def split(model):
        # On the antibody side use only the H/L chains named in the identifier.
        # Previously every non-antigen chain counted as antibody, so a second Fab
        # copy in the asymmetric unit (e.g. chain C of 4h8w) was counted as a
        # contact partner. The constant domains are also dropped, since pipelines
        # differ in keeping them (our Fv has 119 residues, a baseline Fab 212).
        ab, ag = [], []
        for ch in model:
            if ch.id in ag_chains:
                ag.extend(ch)
            elif ab_chains is None or ch.id in ab_chains:
                ab.extend(r for r in ch if r.id[1] <= FV_MAX_RESSEQ)
        return ab, ag

    ab_r, ag_r = split(ref)
    ab_g, ag_g = split(gen)
    if not ab_r or not ag_r or not ab_g or not ag_g:
        return None

    ka_r, xa_r = heavy_atoms(ab_r); kb_r, xb_r = heavy_atoms(ag_r)
    ka_g, xa_g = heavy_atoms(ab_g); kb_g, xb_g = heavy_atoms(ag_g)

    nat = contact_pairs(ka_r, xa_r, kb_r, xb_r, cutoff)
    gen_c = contact_pairs(ka_g, xa_g, kb_g, xb_g, cutoff)
    if not nat:
        return None

    def is_h3(pair):
        (ch, num, _ic), _ = pair
        return ch == h3_chain and lo <= num <= hi

    nat_h3 = {p for p in nat if is_h3(p)}
    res = {
        'n_all': len(nat),
        'n_h3': len(nat_h3),
        'fnat_all': len(nat & gen_c) / len(nat),
        'fnat_h3': (len(nat_h3 & gen_c) / len(nat_h3)) if nat_h3 else float('nan'),
    }
    return res


def run_model(root, limit_ctx=None, allow=None):
    """root = the parent of .../<model>/<config_subdir>; walks each ctx folder."""
    subs = [d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d)) and not d.startswith('_')]
    if not subs:
        return []
    base = os.path.join(root, subs[0])
    rows = []
    cases = sorted(os.listdir(base))
    for c in cases:
        d = os.path.join(base, c)
        meta = os.path.join(d, 'metadata.json')
        ref = os.path.join(d, 'reference.pdb')
        if not (os.path.exists(meta) and os.path.exists(ref)):
            continue
        M = json.load(open(meta))
        ident = M['identifier']
        if allow is not None and ident not in allow:
            continue
        it = M['items'][0]
        h3c = it['residue_first'][0]
        lo, hi = it['residue_first'][1], it['residue_last'][1]
        ag = set(ident.split('_')[3])
        abset = set(ident.split('_')[1] + ident.split('_')[2])
        h3dir = os.path.join(d, 'H_CDR3')
        if not os.path.isdir(h3dir):
            continue
        for f in sorted(os.listdir(h3dir)):
            if not f.endswith('.pdb'):
                continue
            # REF*.pdb is the native itself (fnat = 1.0); counting it as a design
            # inflates the mean. The scorer (relax_eval) filtered it with
            # not fn.startswith("REF"), but this script had no such filter, so the
            # contamination differed from model to model.
            if f.upper().startswith('REF'):
                continue
            r = fnat_for_case(ref, os.path.join(h3dir, f), h3c, lo, hi, ag,
                              ab_chains=abset)
            if r:
                r.update(ctx=ident, sample=f[:-4])
                rows.append(r)
        if limit_ctx and len({x['ctx'] for x in rows}) >= limit_ctx:
            break
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--label', default='')
    ap.add_argument('--limit-ctx', type=int, default=0)
    ap.add_argument('--allow-json', default='')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    allow = set(json.load(open(a.allow_json))) if a.allow_json else None
    rows = run_model(a.root, a.limit_ctx or None, allow)
    if not rows:
        print(f'{a.label}: no rows'); sys.exit(0)
    fa = [r['fnat_all'] for r in rows]
    fh = [r['fnat_h3'] for r in rows if r['fnat_h3'] == r['fnat_h3']]
    na = [r['n_all'] for r in rows]; nh = [r['n_h3'] for r in rows]
    print(f"{a.label:<22} n_sample={len(rows):4d}  "
          f"Fnat_all={np.mean(fa):.3f}  Fnat_H3={np.mean(fh):.3f}  "
          f"contacts all={np.mean(na):.0f} h3={np.mean(nh):.1f}")
    if a.out:
        json.dump(rows, open(a.out, 'w'))
