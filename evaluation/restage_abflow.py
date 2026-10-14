#!/usr/bin/env python
"""Rearrange the AbFlow outputs to match our reference structures.

Two corrections are applied.
1) Chain names: AbFlow renames chain IDs in some contexts (e.g. 3rkd_H_L_A ->
   B, C, D). Matching by letter fails, so we match by sequence.
2) One heavy-chain C-terminal residue: the AbFlow output is always one residue
   longer than our reference.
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
#   ABFLOWMENT_BASELINES  baseline repository root (MEAN / dyMEAN / AbFlow)
ABFLOWMENT_BASELINES = _os.environ.get('ABFLOWMENT_BASELINES', '/home/jovyan/AbFlowment/baselines')
import glob, json, os, re, shutil, sys

AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
ALLOW = sorted(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
P2C = {c.split('_')[0].lower(): c for c in ALLOW}
BASE = ABFLOWMENT_SAMPLES + '/rabd35/Base/run'


def chain_seqs(path):
    out = {}
    for ln in open(path):
        if not ln.startswith('ATOM'):
            continue
        ch = ln[21]
        key = (int(ln[22:26]), ln[26])
        out.setdefault(ch, {}).setdefault(key, AA3.get(ln[17:20].strip(), 'X'))
    return {c: ''.join(v[k] for k in sorted(v)) for c, v in out.items()}


def ident(a, b):
    """3-mer Jaccard; robust to length differences and offsets."""
    if not a or not b:
        return 0.0
    A = {a[i:i+3] for i in range(len(a) - 2)}
    B = {b[i:i+3] for i in range(len(b) - 2)}
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def remap_and_trim(src, dst, ref_seqs, hchain):
    src_seqs = chain_seqs(src)
    # If the chain letters already match ours, keep them (most contexts).
    if set(src_seqs) == set(ref_seqs):
        mapping = {c: c for c in src_seqs}
        inv = dict(mapping)
        src_h = hchain
        res = []
        for ln in open(src):
            if ln.startswith('ATOM') and ln[21] == src_h:
                k = (int(ln[22:26]), ln[26])
                if k not in res:
                    res.append(k)
        # AbFlow usually writes one extra residue at the heavy C-terminus; trim only then.
        drop = max(res) if (res and len(res) == len(ref_seqs[hchain]) + 1) else None
        with open(dst, 'w') as o:
            for ln in open(src):
                if not ln.startswith('ATOM'):
                    continue
                if ln[21] == src_h and (int(ln[22:26]), ln[26]) == drop:
                    continue
                o.write(ln)
        return True, 'identity'
    # Otherwise match by sequence.
    mapping = {}
    used = set()
    for sc, ss in sorted(src_seqs.items(), key=lambda kv: -len(kv[1])):
        best, bi = None, -1.0
        for rc, rs in ref_seqs.items():
            if rc in used:
                continue
            i = ident(ss, rs)
            if i > bi:
                best, bi = rc, i
        if best is None or bi < 0.3:
            return False, f'chain match failed {sc} (best {bi:.2f})'
        mapping[sc] = best
        used.add(best)
    inv = {v: k for k, v in mapping.items()}
    if hchain not in inv:
        return False, 'no heavy chain matched'
    src_h = inv[hchain]
    # Drop one heavy C-terminal residue, only when it is exactly one longer than ref.
    res = []
    for ln in open(src):
        if ln.startswith('ATOM') and ln[21] == src_h:
            k = (int(ln[22:26]), ln[26])
            if k not in res:
                res.append(k)
    drop = max(res) if (res and len(res) == len(ref_seqs[hchain]) + 1) else None
    with open(dst, 'w') as o:
        for ln in open(src):
            if not ln.startswith('ATOM'):
                continue
            ch = ln[21]
            if ch not in mapping:
                continue
            if ch == src_h and (int(ln[22:26]), ln[26]) == drop:
                continue
            o.write(ln[:21] + mapping[ch] + ln[22:])
    return True, mapping


def run(src_root, dest, lister):
    shutil.rmtree(dest, ignore_errors=True)
    refs = {}
    for ctx in ALLOW:
        d = glob.glob(f'{BASE}/*_{ctx}_*')
        if d:
            refs[ctx] = chain_seqs(f'{d[0]}/reference.pdb')
    n = 0
    bad = {}
    for k, ctx, f in lister(src_root):
        if ctx not in refs:
            continue
        o = f'{dest}/design/{k:04d}'
        os.makedirs(o, exist_ok=True)
        ok, info = remap_and_trim(f, f'{o}/{ctx}.pdb', refs[ctx], ctx.split('_')[1])
        if ok:
            n += 1
        else:
            bad.setdefault(ctx, info)
            try:
                os.remove(f'{o}/{ctx}.pdb')
            except OSError:
                pass
    ctxs = {os.path.basename(p)[:-4] for p in glob.glob(f'{dest}/design/*/*.pdb')}
    print(f'  {os.path.basename(dest)}: {n} files, {len(ctxs)}/25 contexts')
    for c, i in list(bad.items())[:5]:
        print(f'     failed {c}: {i}')
    return ctxs


def list_design(root):
    for sd in sorted(glob.glob(f'{root}/seed_*')):
        k = int(os.path.basename(sd).split('_')[1])
        for f in glob.glob(f'{sd}/*.pdb'):
            b = os.path.basename(f)[:-4]
            if b.endswith('_original'):
                continue
            ctx = P2C.get(b.lower())
            if ctx:
                yield k, ctx, f


def parsable(f):
    for ln in open(f):
        if ln.startswith('ATOM'):
            try:
                float(ln[30:38]); float(ln[38:46]); float(ln[46:54])
            except ValueError:
                return False
    return True


def list_opt(root):
    for d in sorted(glob.glob(f'{root}/*')):
        ctx = P2C.get(os.path.basename(d).lower())
        if not ctx or not os.path.isdir(d):
            continue
        for f in sorted(glob.glob(f'{d}/*.pdb')):
            m = re.search(r'_(\d+)_\d+\.pdb$', os.path.basename(f))
            if m and parsable(f):
                yield int(m.group(1)), ctx, f


import sys
_opt_src = sys.argv[1] if len(sys.argv) > 1 else ABFLOWMENT_BASELINES + '/AbFlow/results_rabd58_opt'
run(ABFLOWMENT_BASELINES + '/AbFlow/results_rabd58_multi',
    ABFLOWMENT_SAMPLES + '/_restage25/AbFlowDesign', list_design) if False else None
run(_opt_src, ABFLOWMENT_SAMPLES + '/_restage25/AbFlowOpt', list_opt)
