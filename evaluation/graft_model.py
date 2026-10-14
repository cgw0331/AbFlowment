#!/usr/bin/env python
"""Graft a model-designed CDR-H3 into our native complex (shared by AbX / AbFlow / MEAN).

--per-chain: derive the rigid transform from the framework of the H3 chain only.
  AbFlow writes H and L in different local frames (measured: H 24.67 A / L 23.99 A
  in one context, H 52.59 A / L 34.33 A in another), so fitting H and L together
  yields a compromise transform that is wrong for both.

Why this is needed
-----------
The AbX output differs from our evaluation protocol in two ways.

1. Residues are renumbered from 1, so the Chothia numbering (and its insertion
   codes) is lost.
2. The antigen is cropped around the epitope (1a14: 385 -> 127 residues).

Scoring that directly would compute dG over a smaller interface and change the
Fnat denominator, making the numbers incomparable with the other models - the
same failure that made the GeoAB metrics meaningless through a numbering mismatch.

How it is solved
-------------
The AbX H/L sequences match our reference (checked: 120/120 on 1a14) and the
coordinates differ by a pure rigid transform (framework Kabsch RMSD 0.0000 A).
So we

  (1) fit the rigid transform from AbX to our frame on the framework CA atoms
      (excluding H3),
  (2) apply it to the designed H3 atoms, and
  (3) replace only the H3 residues of our reference, giving a complete complex.

The result has the same "H3 inserted into a fixed framework" form as our model
and DiffAb, so the same scoring protocol and metric implementations apply.
"""
import argparse, glob, json, os, sys
import numpy as np

AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}


def read_atoms(path):
    """Keep each ATOM record together with its original line."""
    out = []
    for l in open(path):
        if l.startswith('ATOM'):
            out.append({
                'line': l.rstrip('\n'),
                'name': l[12:16].strip(),
                'resname': l[17:20].strip(),
                'chain': l[21],
                'resseq': int(l[22:26]),
                'icode': l[26],
                'xyz': np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])]),
            })
    return out


def residues(atoms, chain):
    """Residue list ordered by (resseq, icode)."""
    seen = {}
    for a in atoms:
        if a['chain'] != chain:
            continue
        seen.setdefault((a['resseq'], a['icode']), []).append(a)
    return [seen[k] for k in sorted(seen)]


def seq_of(res):
    return ''.join(AA3.get(r[0]['resname'], 'X') for r in res)


def kabsch(P, Q):
    """The (R, t) that fits P onto Q: P @ R + t ~ Q."""
    pc, qc = P.mean(0), Q.mean(0)
    P0, Q0 = P - pc, Q - qc
    V, S, W = np.linalg.svd(P0.T @ Q0)
    d = np.sign(np.linalg.det(V @ W))
    R = V @ np.diag([1, 1, d]) @ W
    rms = np.sqrt((((P0 @ R) - Q0) ** 2).sum(1).mean())
    return R, qc - pc @ R, rms


def ca_of(res):
    out = []
    for r in res:
        ca = next((a for a in r if a['name'] == 'CA'), None)
        out.append(ca['xyz'] if ca else np.full(3, np.nan))
    return np.array(out)


def fmt(a, xyz):
    l = a['line']
    return f"{l[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{l[54:]}"


def graft_one(ref_pdb, abx_pdb, h3_chain, lo, hi, l_chain, tol=1.0, per_chain=False):
    ref = read_atoms(ref_pdb)
    abx = read_atoms(abx_pdb)

    ref_h = residues(ref, h3_chain)
    abx_h = residues(abx, h3_chain)
    if seq_of(ref_h) != seq_of(abx_h) and len(ref_h) != len(abx_h):
        return None, f'H chain length mismatch ref={len(ref_h)} abx={len(abx_h)}'

    # Position of our H3 in the sequence (matched on the numbering, insertion codes included)
    h3_idx = [i for i, r in enumerate(ref_h) if lo <= r[0]['resseq'] <= hi]
    if not h3_idx:
        return None, f'H3 range {lo}-{hi} not found in ref'
    fw_idx_h = [i for i in range(min(len(ref_h), len(abx_h))) if i not in set(h3_idx)]

    # Rigid transform from the framework CA atoms (H and L together)
    P = [ca_of([abx_h[i]])[0] for i in fw_idx_h]
    Q = [ca_of([ref_h[i]])[0] for i in fw_idx_h]
    if l_chain:
        ref_l, abx_l = residues(ref, l_chain), residues(abx, l_chain)
        for i in range(min(len(ref_l), len(abx_l))):
            P.append(ca_of([abx_l[i]])[0]); Q.append(ca_of([ref_l[i]])[0])
    if per_chain:
        # Use only the framework of the H3 chain (handles per-chain frames)
        P = [ca_of([abx_h[i]])[0] for i in fw_idx_h]
        Q = [ca_of([ref_h[i]])[0] for i in fw_idx_h]
    P, Q = np.array(P), np.array(Q)
    ok = ~(np.isnan(P).any(1) | np.isnan(Q).any(1))
    R, t, rms = kabsch(P[ok], Q[ok])
    if rms > tol:
        return None, f'framework fit failed RMSD={rms:.3f}A (>{tol})'

    # Replace: the H3 residues of ref become the transformed abx H3
    new_h3 = []
    for k, i in enumerate(h3_idx):
        src = abx_h[i]
        tgt_num, tgt_ic = ref_h[i][0]['resseq'], ref_h[i][0]['icode']
        for a in src:
            x = a['xyz'] @ R + t
            l = a['line']
            # Residue names come from the AbX design, numbering from our Chothia scheme
            line = (f"{l[:17]}{a['resname']:>3}{l[20]}{h3_chain}"
                    f"{tgt_num:4d}{tgt_ic}{l[27:30]}"
                    f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{l[54:]}")
            new_h3.append(line)

    drop = {(h3_chain, ref_h[i][0]['resseq'], ref_h[i][0]['icode']) for i in h3_idx}
    out = []
    inserted = False
    for a in ref:
        key = (a['chain'], a['resseq'], a['icode'])
        if key in drop:
            if not inserted:
                out.extend(new_h3); inserted = True
            continue
        out.append(a['line'])
    if not inserted:
        out.extend(new_h3)
    return out, f'OK rms={rms:.4f}A h3={len(h3_idx)} residues'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--abx-out', required=True, help='AbX --output_dir (containing design/)')
    ap.add_argument('--meta-src', required=True, help='the <...>/run directory of our samples')
    ap.add_argument('--dest-root', required=True)
    ap.add_argument('--model-name', default='AbX')
    ap.add_argument('--allow-json', default='')
    ap.add_argument('--per-chain', action='store_true',
                    help='fit on the H3 chain framework only (for per-chain frames, as in AbFlow)')
    ap.add_argument('--tol', type=float, default=1.0,
                    help='upper bound on the framework fit RMSD (A)')
    ap.add_argument('--glob', default='',
                    help="when the sample file pattern is not <idx>/<ctx>.pdb")
    a = ap.parse_args()

    allow = set(json.load(open(a.allow_json))) if a.allow_json else None
    meta = {}
    for m in glob.glob(os.path.join(a.meta_src, '*', 'metadata.json')):
        meta[json.load(open(m))['identifier']] = m
    if not meta:
        sys.exit(f'failed to index metadata: {a.meta_src}')

    design_root = os.path.join(a.abx_out, 'design')
    per = {}
    for sd in sorted(glob.glob(os.path.join(design_root, '*'))):
        b = os.path.basename(sd)
        if not (os.path.isdir(sd) and b.isdigit()):
            continue
        for p in glob.glob(os.path.join(sd, '*.pdb')):
            ctx = os.path.basename(p)[:-4]
            if allow is not None and ctx not in allow:
                continue
            per.setdefault(ctx, {})[int(b)] = p

    made = fail = 0
    for i, ctx in enumerate(sorted(per)):
        if ctx not in meta:
            print(f'  !! no metadata: {ctx}'); fail += 1; continue
        M = json.load(open(meta[ctx]))
        it = next(x for x in M['items'] if x.get('tag') == 'H_CDR3')
        h3c = it['residue_first'][0]
        lo, hi = it['residue_first'][1], it['residue_last'][1]
        parts = ctx.split('_')
        l_chain = parts[2] if len(parts) > 2 and parts[2].strip() else ''
        ref_pdb = os.path.join(os.path.dirname(meta[ctx]), 'reference.pdb')

        dst = os.path.join(a.dest_root, a.model_name, 'run',
                           f'{i:04d}_{ctx}_2026_10_06__00_00_00')
        os.makedirs(os.path.join(dst, 'H_CDR3'), exist_ok=True)
        import shutil
        shutil.copy(meta[ctx], os.path.join(dst, 'metadata.json'))
        shutil.copy(ref_pdb, os.path.join(dst, 'reference.pdb'))

        nok = 0
        msg = ''
        for idx, p in sorted(per[ctx].items()):
            lines, msg = graft_one(ref_pdb, p, h3c, lo, hi, l_chain,
                                   tol=a.tol, per_chain=a.per_chain)
            if lines is None:
                continue
            with open(os.path.join(dst, 'H_CDR3', f'{idx:04d}.pdb'), 'w') as f:
                f.write('\n'.join(lines) + '\nEND\n')
            nok += 1
        if nok:
            made += 1
            print(f'  {ctx}: {nok}/{len(per[ctx])} grafted  {msg}')
        else:
            fail += 1
            print(f'  !! {ctx}: all failed  {msg}')
    print(f'\ngrafting done: {made} ctx, {fail} failed')
    print(f'destination: {os.path.join(a.dest_root, a.model_name, "run")}')


if __name__ == '__main__':
    main()
