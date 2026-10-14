#!/usr/bin/env python
"""Restore the AbFlow outputs into our evaluation frame and numbering.

Why this is needed
-----------
Our conversion scripts (`jobs/abflow_{multi,opt}_to_papergrade.py`) only renumbered
IMGT to Chothia and did not align the framework. AbFlow, however, writes each
antibody chain in its own local frame. Measured on RAbD35:

  antigen CA RMSD vs native      0.0000 A   (the antigen is in native coordinates)
  H chain CA RMSD vs native     19 to 52 A   (a different shift per chain)
  L chain CA RMSD vs native     17 to 34 A
  within-chain RMSD after fit  0.47 to 0.79 A  (the structure itself is intact)

The antibody was therefore scored more than 20 A away from the antigen, which blew
up dG (mean dG +21.23, delta-mean +44.24 REU). That is a defect of our conversion,
not a property of the model.

How it is restored
---------
1. Per chain, Kabsch-fit the framework CA atoms (excluding H3) onto our reference,
   giving a rigid transform for that chain.
2. Apply the transform to every atom of that chain.
3. Take the antigen from our reference (identical, since the AbFlow antigen is
   already in native coordinates).
4. Renumber to our Chothia scheme. The framework sequences are identical, so the
   positions map one to one; AbFlow designs a variable-length H3, so its residues
   are numbered from our H3 start and any excess gets insertion codes. Without this
   step the native and designed contact keys of Fnat disagree, which is what made
   the GeoAB metrics meaningless.

A remaining task difference (not a bug, so it is stated in the paper)
--------------------------------------------------
AbFlow changes the CDR-H3 length: only 2 of the 35 RAbD35 contexts keep our H chain
length. Our task is fixed-length redesign, so position-wise sequence recovery (AAR)
is undefined when the length differs. Even after restoration we report only the
energy and contact metrics, not AAR/CAAR.
"""
import argparse, glob, json, os, shutil, sys
import numpy as np

AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}


def read(path):
    """Read ATOM records, skipping lines whose coordinate columns are broken.

    The full-redesign output of AbFlow-Opt contains lines whose coordinates overrun
    the 8-character PDB field and run together, like '1-772.39' (15 of 660 files).
    Those structures are broken, so the caller drops them.
    """
    out = []
    for l in open(path):
        if l.startswith('ATOM'):
            try:
                float(l[30:38]); float(l[38:46]); float(l[46:54])
            except ValueError:
                raise ValueError('broken coordinate columns')
            out.append({'line': l.rstrip('\n'), 'name': l[12:16].strip(),
                        'resname': l[17:20].strip(), 'chain': l[21],
                        'resseq': int(l[22:26]), 'icode': l[26],
                        'xyz': np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])})
    return out


def by_res(atoms, chain):
    d = {}
    for a in atoms:
        if a['chain'] == chain:
            d.setdefault((a['resseq'], a['icode']), []).append(a)
    return [d[k] for k in sorted(d)]


def seq_of(res):
    return ''.join(AA3.get(r[0]['resname'], 'X') for r in res)


def ca(res):
    out = []
    for r in res:
        c = next((a for a in r if a['name'] == 'CA'), None)
        out.append(c['xyz'] if c else np.full(3, np.nan))
    return np.array(out)


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    P0, Q0 = P - pc, Q - qc
    V, S, W = np.linalg.svd(P0.T @ Q0)
    R = V @ np.diag([1, 1, np.sign(np.linalg.det(V @ W))]) @ W
    return R, qc - pc @ R, np.sqrt((((P0 @ R) - Q0) ** 2).sum(1).mean())


ICODES = ' ABCDEFGHIJKLMNOPQRSTUVWXYZ'


def h3_numbers(n, lo, hi):
    """Assign our Chothia numbers to n H3 residues; any excess gets insertion codes at hi."""
    out = []
    num = lo
    while len(out) < n and num <= hi:
        out.append((num, ' ')); num += 1
    k = 1
    while len(out) < n:
        out.append((hi, ICODES[k])); k += 1
        if k >= len(ICODES):
            return None
    return out


def restore_one(ref_pdb, src_pdb, h3c, lo, hi, l_chain, ag_chains, tol=1.5):
    ref, src = read(ref_pdb), read(src_pdb)
    ref_h, src_h = by_res(ref, h3c), by_res(src, h3c)
    if not src_h:
        return None, f'chain {h3c} absent from the design'

    so, sa = seq_of(ref_h), seq_of(src_h)
    h3_idx = [i for i, r in enumerate(ref_h) if lo <= r[0]['resseq'] <= hi]
    if not h3_idx:
        return None, f'H3 {lo}-{hi} not found in ref'
    a_h3, b_h3 = h3_idx[0], h3_idx[-1]

    # Derive the framework correspondence by sequence alignment. A fixed-length
    # comparison fails on the single residue AbFlow appends at the C-terminus
    # (measured: 33 of 35 contexts).
    import difflib
    fmap = {}   # our index -> design index (framework outside H3 only)
    for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, so, sa).get_opcodes():
        if t != 'equal':
            continue
        for k in range(i2 - i1):
            i, j = i1 + k, j1 + k
            if i < a_h3 or i > b_h3:
                fmap[i] = j
    pre_pairs = sorted((i, j) for i, j in fmap.items() if i < a_h3)
    post_pairs = sorted((i, j) for i, j in fmap.items() if i > b_h3)
    if len(pre_pairs) < 15 or len(post_pairs) < 5:
        return None, f'too few framework correspondences (N-term {len(pre_pairs)}, C-term {len(post_pairs)})'
    # The design-side H3 span runs from after the last N-terminal match to before
    # the first C-terminal match
    s_lo, s_hi = pre_pairs[-1][1] + 1, post_pairs[0][1] - 1
    n_h3_src = s_hi - s_lo + 1
    if n_h3_src < 3 or n_h3_src > 30:
        return None, f'implausible design H3 length ({n_h3_src})'

    out_lines = []
    chain_tf = {}

    # --- per-chain rigid transform (the H3 chain uses only the matched framework CA) ---
    for ch in [h3c] + ([l_chain] if l_chain else []):
        r_res, s_res = by_res(ref, ch), by_res(src, ch)
        if not s_res:
            continue
        if ch == h3c:
            P = np.array([ca([s_res[j]])[0] for _, j in pre_pairs + post_pairs])
            Q = np.array([ca([r_res[i]])[0] for i, _ in pre_pairs + post_pairs])
        else:
            n = min(len(r_res), len(s_res))
            P, Q = ca(s_res[:n]), ca(r_res[:n])
        ok = ~(np.isnan(P).any(1) | np.isnan(Q).any(1))
        if ok.sum() < 20:
            return None, f'{ch}: too few CA atoms to fit'
        R, t, rms = kabsch(P[ok], Q[ok])
        if rms > tol:
            return None, f'{ch}: framework fit failed RMSD={rms:.2f}A'
        chain_tf[ch] = (s_res, r_res, R, t, rms)

    # --- H chain: framework keeps our numbering one to one, H3 is renumbered ---
    s_res, r_res, R, t, rms_h = chain_tf[h3c]
    nums = h3_numbers(n_h3_src, lo, hi)
    if nums is None:
        return None, f'failed to number {n_h3_src} H3 residues'
    inv = {j: i for i, j in fmap.items()}
    for j, res in enumerate(s_res):
        if j in inv:
            i = inv[j]
            tgt = (r_res[i][0]['resseq'], r_res[i][0]['icode'])
        elif s_lo <= j <= s_hi:
            tgt = nums[j - s_lo]
        else:
            continue                      # drop unmatched extra residues (e.g. at the C-terminus)
        for at in res:
            x = at['xyz'] @ R + t
            l = at['line']
            out_lines.append(f"{l[:21]}{h3c}{tgt[0]:4d}{tgt[1]}{l[27:30]}"
                             f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{l[54:]}")

    # --- L chain ---
    if l_chain and l_chain in chain_tf:
        s_res, r_res, R, t, _ = chain_tf[l_chain]
        for i, res in enumerate(s_res):
            if i >= len(r_res):
                break
            tgt = (r_res[i][0]['resseq'], r_res[i][0]['icode'])
            for at in res:
                x = at['xyz'] @ R + t
                l = at['line']
                out_lines.append(f"{l[:21]}{l_chain}{tgt[0]:4d}{tgt[1]}{l[27:30]}"
                                 f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{l[54:]}")

    # --- antigen: taken unchanged from our reference ---
    for a in ref:
        if a['chain'] in ag_chains:
            out_lines.append(a['line'])

    return out_lines, f'OK fwRMSD={rms_h:.3f}A H3={n_h3_src} residues (native {len(h3_idx)})'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-root', required=True, help='the <...>/design/<idx>/<ctx>.pdb layout')
    ap.add_argument('--meta-src', required=True)
    ap.add_argument('--dest-root', required=True)
    ap.add_argument('--model-name', required=True)
    ap.add_argument('--allow-json', default='')
    ap.add_argument('--tol', type=float, default=1.5)
    a = ap.parse_args()

    allow = set(json.load(open(a.allow_json))) if a.allow_json else None
    meta = {}
    for m in glob.glob(os.path.join(a.meta_src, '*', 'metadata.json')):
        meta[json.load(open(m))['identifier']] = m

    per = {}
    for sd in sorted(glob.glob(os.path.join(a.src_root, 'design', '*'))):
        b = os.path.basename(sd)
        if not (os.path.isdir(sd) and b.isdigit()):
            continue
        for p in glob.glob(os.path.join(sd, '*.pdb')):
            ctx = os.path.basename(p)[:-4]
            if allow is not None and ctx not in allow:
                continue
            per.setdefault(ctx, {})[int(b)] = p

    made = fail = 0
    rmss, h3len = [], []
    for i, ctx in enumerate(sorted(per)):
        if ctx not in meta:
            print(f'  !! no metadata: {ctx}'); fail += 1; continue
        M = json.load(open(meta[ctx]))
        it = next(x for x in M['items'] if x.get('tag') == 'H_CDR3')
        h3c = it['residue_first'][0]
        lo, hi = it['residue_first'][1], it['residue_last'][1]
        parts = ctx.split('_')
        l_chain = parts[2] if len(parts) > 2 and parts[2].strip() else ''
        ag = set(''.join(parts[3:]))
        ref_pdb = os.path.join(os.path.dirname(meta[ctx]), 'reference.pdb')

        dst = os.path.join(a.dest_root, a.model_name, 'run',
                           f'{i:04d}_{ctx}_2026_10_06__00_00_00')
        os.makedirs(os.path.join(dst, 'H_CDR3'), exist_ok=True)
        shutil.copy(meta[ctx], os.path.join(dst, 'metadata.json'))
        shutil.copy(ref_pdb, os.path.join(dst, 'reference.pdb'))

        nok, msg = 0, ''
        for idx, p in sorted(per[ctx].items()):
            try:
                lines, msg = restore_one(ref_pdb, p, h3c, lo, hi, l_chain, ag, a.tol)
            except ValueError as e:
                msg = f'dropped, broken: {e}'; lines = None
            if lines is None:
                continue
            with open(os.path.join(dst, 'H_CDR3', f'{idx:04d}.pdb'), 'w') as f:
                f.write('\n'.join(lines) + '\nEND\n')
            nok += 1
            if 'fwRMSD' in msg:
                rmss.append(float(msg.split('fwRMSD=')[1].split('A')[0]))
                h3len.append(int(msg.split('H3=')[1].split(' residues')[0]))
        if nok:
            made += 1; print(f'  {ctx}: {nok}/{len(per[ctx])}  {msg}')
        else:
            fail += 1; print(f'  !! {ctx}: all failed  {msg}')
            shutil.rmtree(dst, ignore_errors=True)
    print(f'\nrestored {made} ctx, {fail} failed')
    if rmss:
        print(f'framework fit RMSD: median {np.median(rmss):.3f}  max {max(rmss):.3f} A')
        print(f'design H3 length: median {np.median(h3len):.0f}  range {min(h3len)}-{max(h3len)}')


if __name__ == '__main__':
    sys.exit(main())
