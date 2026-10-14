#!/usr/bin/env python
"""Rearrange the raw baseline outputs into the <root>/design/<NNNN>/<ctx>.pdb layout
that graft_model.py expects.

Source layouts
  MEAN            results_rabd58_multi/<ctx>/<pdb>__sNN.pdb
  AbFlow-Design   results_rabd58_multi/seed_<N>/<pdb>.pdb
  AbFlow-Opt      results_rabd58_opt/<pdb>/<pdb>_<k>_0.pdb
  MEAN-opt        results_rabd*_opt/<ctx>/<pdb>__sNN.pdb   (same format as MEAN)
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
import glob, json, os, re, sys, shutil

ALLOW = sorted(json.load(open(ABFLOWMENT_WORK + '/rabd_clean25.json')))
PDB2CTX = {c.split('_')[0].lower(): c for c in ALLOW}
B = ABFLOWMENT_BASELINES
OUT = ABFLOWMENT_SAMPLES + '/_restage25'


def put(dest, idx, ctx, src):
    d = os.path.join(dest, 'design', f'{idx:04d}')
    os.makedirs(d, exist_ok=True)
    tgt = os.path.join(d, f'{ctx}.pdb')
    if os.path.exists(tgt):
        os.remove(tgt)
    os.symlink(os.path.realpath(src), tgt)


def mean_like(root, dest):
    n = 0
    for cdir in glob.glob(f'{root}/*'):
        ctx = os.path.basename(cdir)
        if ctx not in ALLOW:
            continue
        for f in sorted(glob.glob(f'{cdir}/*__s[0-9][0-9].pdb')):
            k = int(re.search(r'__s(\d+)\.pdb$', f).group(1))
            put(dest, k, ctx, f); n += 1
    return n


def abflow_design(root, dest):
    n = 0
    for sd in sorted(glob.glob(f'{root}/seed_*')):
        k = int(os.path.basename(sd).split('_')[1])
        for f in glob.glob(f'{sd}/*.pdb'):
            b = os.path.basename(f)[:-4]
            if b.endswith('_original'):
                continue
            ctx = PDB2CTX.get(b.lower())
            if ctx:
                put(dest, k, ctx, f); n += 1
    return n


def abflow_opt(root, dest):
    n = 0
    for cdir in glob.glob(f'{root}/*'):
        if not os.path.isdir(cdir):
            continue
        ctx = PDB2CTX.get(os.path.basename(cdir).lower())
        if not ctx:
            continue
        for f in sorted(glob.glob(f'{cdir}/*_[0-9]_*.pdb')):
            m = re.search(r'_(\d+)_\d+\.pdb$', os.path.basename(f))
            if m:
                put(dest, int(m.group(1)), ctx, f); n += 1
    return n


JOBS = {
    'MEAN':          (mean_like,      f'{B}/MEAN/results_rabd58_multi'),
    'MEANopt':       (mean_like,      f'{B}/MEAN/results_rabd35_opt'),
    'AbFlowDesign':  (abflow_design,  f'{B}/AbFlow/results_rabd58_multi'),
    'AbFlowOpt':     (abflow_opt,     f'{B}/AbFlow/results_rabd58_opt'),
}

for name, (fn, root) in JOBS.items():
    dest = f'{OUT}/{name}'
    shutil.rmtree(dest, ignore_errors=True)
    if not os.path.isdir(root):
        print(f'  {name}: source not found {root}'); continue
    n = fn(root, dest)
    idxs = sorted(os.listdir(f'{dest}/design')) if os.path.isdir(f'{dest}/design') else []
    ctxs = {os.path.basename(p)[:-4] for p in glob.glob(f'{dest}/design/*/*.pdb')}
    print(f'  {name}: {n} files, {len(idxs)} design indices, {len(ctxs)}/25 contexts')
