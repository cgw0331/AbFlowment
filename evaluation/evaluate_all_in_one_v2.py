#!/usr/bin/env python3
"""All-in-one antibody CDR-H3 generation evaluator.

Computes the standard metrics used in modern antibody design papers:
  - AAR    : Amino Acid Recovery (H3 seq vs native)
  - CAAR   : Contact-AAR (AAR restricted to native antigen-contact residues)
  - PPL    : ESM2 pseudo-perplexity on H3 (in framework context)
  - RMSD   : CDR-H3 backbone RMSD vs native (after framework alignment)
  - TM     : TM-score on the antibody chains (vs native)
  - Fnat   : Fraction of native antibody-antigen contacts preserved
  - iRMSD  : Interface backbone RMSD (residues within 10 Å of partner)
  - DockQ  : 0.5*Fnat + 0.5*0.5*[ 1/(1+(iRMSD/1.5)^2) + 1/(1+(LRMSD/8.5)^2) ]
  - EpiF1  : F1 of predicted antigen-epitope contact residues vs native
  - n_liab : count of sequence liability motifs in generated H3
  + dG     : paper-grade Rosetta dG (looked up from a precomputed CSV)

Layout expected (matches our run_model_sampling_all.py output):
  <compare_root>/<model>/<config_subdir>/<idx>_<pdb>_<H>_<L>_<AG>_<ts>/
    metadata.json           # contains residue_first/_last per CDR + identifier
    reference.pdb           # native complex
    H_CDR3/<rank>.pdb       # generated samples (sample idx)

Runs in the **cgw_FMAb env** (needs torch, biopython, esm if PPL enabled).
"""
import argparse, csv, glob, json, os, re, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1


# ---------- liability motifs (per AbX / AbNovo conventions) ----------
LIAB_PATTERNS = {
    'N-glycosylation'    : re.compile(r'N[^P][ST]'),
    'Asn-deamidation_NG' : re.compile(r'NG'),
    'Asn-deamidation_NS' : re.compile(r'NS'),
    'Asp-isomer_DG'      : re.compile(r'DG'),
    'Asp-isomer_DP'      : re.compile(r'DP'),
    'Asp-isomer_DD'      : re.compile(r'DD'),
    'Asp-isomer_DH'      : re.compile(r'DH'),
    'Asp-isomer_DT'      : re.compile(r'DT'),
    'Asp-isomer_DS'      : re.compile(r'DS'),
    'Met-oxidation'      : re.compile(r'M'),
    'Trp-oxidation'      : re.compile(r'W'),
    'Free-cys'           : re.compile(r'C'),
}


# ============================================================
# PDB parsing helpers
# ============================================================

def parse_pdb_chains(pdb_path):
    """Return dict {chain_id: list of (res_id, res_name, atom_dict)}.
    atom_dict maps atom_name -> np.array(3).
    """
    parser = PDBParser(QUIET=True)
    s = parser.get_structure('s', pdb_path)
    model = next(iter(s))
    out = {}
    for ch in model:
        ch_id = ch.get_id().strip() or ' '
        rows = []
        for r in ch:
            hetflag, resnum, icode = r.get_id()
            if hetflag.strip(): continue   # skip HETATM
            atoms = {a.get_id(): a.get_vector().get_array() for a in r}
            rows.append((resnum, r.get_resname(), atoms))
        out[ch_id] = rows
    return out


def get_h3_residues(chains_dict, chain_id, res_first, res_last):
    """Return list of (resnum, resname, atoms) for CDR-H3 region."""
    if chain_id not in chains_dict:
        return []
    return [(rn, nm, at) for rn, nm, at in chains_dict[chain_id]
            if res_first <= rn <= res_last]


def get_chain_residues(chains_dict, chain_ids):
    """Return concatenated residues across chains."""
    out = []
    for cid in chain_ids:
        if cid in chains_dict:
            out.extend(chains_dict[cid])
    return out


def get_ca_coords(residues):
    """List of (resnum, name) and ndarray of CA coords."""
    info = []; coords = []
    for rn, nm, at in residues:
        if 'CA' in at:
            info.append((rn, nm))
            coords.append(at['CA'])
    return info, np.array(coords) if coords else np.zeros((0, 3))


def get_backbone_coords(residues):
    """Concatenated [N,CA,C,O] per residue. Returns (info, coords)."""
    info = []; coords = []
    for rn, nm, at in residues:
        if all(a in at for a in ('N','CA','C','O')):
            info.append((rn, nm))
            coords.append(np.stack([at['N'], at['CA'], at['C'], at['O']]))
    return info, np.array(coords) if coords else np.zeros((0, 4, 3))


# ============================================================
# Geometry / structural metrics
# ============================================================

def kabsch(P, Q):
    """Find optimal rotation R s.t. RMSD(R @ P + t, Q) minimized.
    Returns (R, t) such that R @ P + t ≈ Q."""
    Pc = P.mean(axis=0); Qc = Q.mean(axis=0)
    P0 = P - Pc; Q0 = Q - Qc
    H = P0.T @ Q0
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = Qc - R @ Pc
    return R, t


def rmsd(P, Q):
    if len(P) != len(Q) or len(P) == 0:
        return float('nan')
    return float(np.sqrt(((P - Q) ** 2).sum(axis=-1).mean()))


def align_and_rmsd(P_to_align, Q_target, P_apply=None):
    """Align P_to_align onto Q_target via Kabsch; optionally apply same transform to P_apply.
    Returns (rmsd_on_target, P_apply_transformed)."""
    if len(P_to_align) != len(Q_target) or len(P_to_align) < 3:
        return float('nan'), P_apply
    R, t = kabsch(P_to_align, Q_target)
    P_aligned = P_to_align @ R.T + t
    rmsd_val = rmsd(P_aligned, Q_target)
    if P_apply is not None:
        P_apply_new = P_apply @ R.T + t
        return rmsd_val, P_apply_new
    return rmsd_val, None


def tm_score(P, Q):
    """Approximate TM-score (after Kabsch alignment). Uses standard formula."""
    if len(P) != len(Q) or len(P) < 3:
        return float('nan')
    R, t = kabsch(P, Q)
    Pa = P @ R.T + t
    d_i = np.sqrt(((Pa - Q) ** 2).sum(axis=-1))
    L = len(Q)
    if L < 15:
        d0 = 0.5
    else:
        d0 = 1.24 * (L - 15) ** (1/3) - 1.8
    d0 = max(d0, 0.5)
    score = float((1.0 / (1.0 + (d_i / d0) ** 2)).mean())
    return score


def contact_set(coords_a, coords_b, info_a, info_b, cutoff=5.0):
    """Return set of (idx_a, idx_b) pairs where ||a-b|| <= cutoff.
    Uses CA-CA distance (fast). info_a/info_b are (resnum, resname) lists."""
    if len(coords_a) == 0 or len(coords_b) == 0:
        return set()
    d2 = ((coords_a[:, None, :] - coords_b[None, :, :]) ** 2).sum(-1)
    iA, iB = np.nonzero(d2 <= cutoff ** 2)
    return set(zip([info_a[i][0] for i in iA], [info_b[i][0] for i in iB]))


# ============================================================
# Sequence metrics
# ============================================================

def aar(seq_gen, seq_ref):
    if not seq_gen or not seq_ref:
        return float('nan')
    matches = sum(a == b for a, b in zip(seq_gen, seq_ref))
    return matches / max(len(seq_ref), 1)


def count_liabilities(seq):
    """Sum of liability motif occurrences."""
    return int(sum(len(p.findall(seq)) for p in LIAB_PATTERNS.values()))


# ============================================================
# Optional ESM2 pseudo-perplexity
# ============================================================

_ESM_MODEL = None
_ESM_BATCH_CONV = None
_ESM_ALPHABET = None


def init_esm(device='cuda'):
    global _ESM_MODEL, _ESM_BATCH_CONV, _ESM_ALPHABET
    if _ESM_MODEL is not None:
        return
    import torch
    from esm import pretrained
    model, alphabet = pretrained.esm2_t33_650M_UR50D()
    model.eval()
    if device == 'cuda':
        model = model.cuda()
    _ESM_MODEL = model
    _ESM_ALPHABET = alphabet
    _ESM_BATCH_CONV = alphabet.get_batch_converter()


def esm_pppl(seq, device='cuda'):
    """Pseudo-perplexity via masked-position log-prob average."""
    import torch
    if _ESM_MODEL is None:
        init_esm(device)
    aas = list(seq)
    if not aas:
        return float('nan')
    # build batch: original
    _, _, tokens = _ESM_BATCH_CONV([('q', seq)])
    if device == 'cuda':
        tokens = tokens.cuda()
    mask_idx = _ESM_ALPHABET.mask_idx
    losses = []
    with torch.no_grad():
        for i in range(len(aas)):
            tok_m = tokens.clone()
            tok_m[0, i + 1] = mask_idx  # +1 for BOS
            out = _ESM_MODEL(tok_m, repr_layers=[])
            logits = out['logits'][0, i + 1]
            target_idx = _ESM_ALPHABET.get_idx(aas[i])
            log_p = torch.log_softmax(logits, dim=-1)[target_idx]
            losses.append(-log_p.item())
    return float(np.exp(np.mean(losses)))


# ============================================================
# Per-sample evaluator
# ============================================================

def parse_partners(identifier):
    """e.g. '1a14_H_L_N' -> H_chain='H', L_chain='L', AG_chains='N'."""
    parts = identifier.split('_')
    pdb = parts[0]
    H = parts[1]
    L = parts[2]
    AG = '_'.join(parts[3:])      # support multi-chain antigen "AD" or "A-D"
    return pdb, H, L, AG


def evaluate_sample(gen_pdb, ref_pdb, h3_chain, h3_first, h3_last,
                    ab_chains, ag_chains,
                    dg_value=None, compute_ppl=False, esm_device='cuda'):
    """Compute all metrics on one sample PDB vs reference."""

    row = {
        'gen_pdb': gen_pdb, 'ref_pdb': ref_pdb,
        'aar': float('nan'), 'caar': float('nan'),
        'rmsd': float('nan'), 'irmsd': float('nan'), 'tm': float('nan'),
        'fnat': float('nan'), 'lrmsd': float('nan'), 'dockq': float('nan'),
        'epi_f1': float('nan'), 'epi_precision': float('nan'), 'epi_recall': float('nan'),
        'n_liab': float('nan'), 'ppl': float('nan'),
        'dg': dg_value if dg_value is not None else float('nan'),
        'h3_len_gen': 0, 'h3_len_ref': 0, 'h3_seq_gen': '', 'h3_seq_ref': '',
    }

    try:
        gen = parse_pdb_chains(gen_pdb)
        ref = parse_pdb_chains(ref_pdb)
    except Exception:
        return row

    # H3 residues
    gen_h3 = get_h3_residues(gen, h3_chain, h3_first, h3_last)
    ref_h3 = get_h3_residues(ref, h3_chain, h3_first, h3_last)
    seq_gen = ''.join(seq1(nm, custom_map={}) or 'X' for _, nm, _ in gen_h3)
    seq_ref = ''.join(seq1(nm, custom_map={}) or 'X' for _, nm, _ in ref_h3)
    row['h3_seq_gen'] = seq_gen; row['h3_seq_ref'] = seq_ref
    row['h3_len_gen'] = len(seq_gen); row['h3_len_ref'] = len(seq_ref)
    row['aar'] = aar(seq_gen, seq_ref)
    row['n_liab'] = count_liabilities(seq_gen)

    # H3 backbone for RMSD
    _, gen_bb = get_backbone_coords(gen_h3)
    _, ref_bb = get_backbone_coords(ref_h3)
    if gen_bb.size and ref_bb.size and gen_bb.shape == ref_bb.shape:
        # Align via CA of H3
        gen_ca = gen_bb[:, 1, :]
        ref_ca = ref_bb[:, 1, :]
        # In the fixed-framework task, Kabsch-aligning the two H3 loops would erase
        # the loop placement that is being designed. The framework is already shared,
        # so we use the direct RMSD.
        if len(gen_ca) == len(ref_ca) and len(gen_ca) >= 3:
            row['rmsd'] = float(np.sqrt(((gen_ca - ref_ca) ** 2).sum(-1).mean()))
        else:
            row['rmsd'] = float('nan')
        rmsd_local, _ = align_and_rmsd(gen_ca, ref_ca)
        row['rmsd_local'] = rmsd_local   # kept for reference (the earlier definition)

    # TM-score on antibody (H + L + framework + H3) CA
    ab_res_gen = get_chain_residues(gen, [h3_chain] + [c for c in ab_chains if c != h3_chain])
    ab_res_ref = get_chain_residues(ref, [h3_chain] + [c for c in ab_chains if c != h3_chain])
    _, ab_ca_gen = get_ca_coords(ab_res_gen)
    _, ab_ca_ref = get_ca_coords(ab_res_ref)
    if ab_ca_gen.shape == ab_ca_ref.shape and len(ab_ca_gen) > 3:
        row['tm'] = tm_score(ab_ca_gen, ab_ca_ref)

    # Antigen chains
    ag_chain_ids = list(ag_chains.replace('-', ''))  # e.g. "AD" -> ['A','D']
    ag_res_gen = get_chain_residues(gen, ag_chain_ids)
    ag_res_ref = get_chain_residues(ref, ag_chain_ids)
    _, ag_ca_gen = get_ca_coords(ag_res_gen)
    _, ag_ca_ref = get_ca_coords(ag_res_ref)
    ag_info_gen, _ = get_ca_coords(ag_res_gen)
    ag_info_ref, _ = get_ca_coords(ag_res_ref)

    # === Native contacts (Fnat) ===
    # use full antibody CA vs antigen CA (5 Å cutoff)
    ab_info_gen, _ = get_ca_coords(ab_res_gen)
    ab_info_ref, _ = get_ca_coords(ab_res_ref)
    nat_contacts = contact_set(ab_ca_ref, ag_ca_ref, ab_info_ref, ag_info_ref, cutoff=5.0)
    gen_contacts = contact_set(ab_ca_gen, ag_ca_gen, ab_info_gen, ag_info_gen, cutoff=5.0)
    if nat_contacts:
        preserved = nat_contacts & gen_contacts
        row['fnat'] = len(preserved) / len(nat_contacts)
    else:
        row['fnat'] = float('nan')

    # === iRMSD, LRMSD, DockQ ===
    # Interface residues = those touching the partner in native (within 10 Å)
    if len(ab_ca_ref) > 0 and len(ag_ca_ref) > 0 and ab_ca_ref.shape == ab_ca_gen.shape:
        d_ab_ag = np.sqrt(((ab_ca_ref[:, None, :] - ag_ca_ref[None, :, :]) ** 2).sum(-1))
        ab_iface_mask = (d_ab_ag.min(axis=1) <= 10.0)
        ag_iface_mask = (d_ab_ag.min(axis=0) <= 10.0)
        if ab_iface_mask.any() and ag_iface_mask.any() and ag_ca_gen.shape == ag_ca_ref.shape:
            iface_ab_gen = ab_ca_gen[ab_iface_mask]
            iface_ab_ref = ab_ca_ref[ab_iface_mask]
            iface_ag_gen = ag_ca_gen[ag_iface_mask]
            iface_ag_ref = ag_ca_ref[ag_iface_mask]
            # iRMSD: align interface, RMSD
            R, t = kabsch(iface_ab_gen, iface_ab_ref)
            iface_combined_gen = np.vstack([iface_ab_gen, iface_ag_gen]) @ R.T + t
            iface_combined_ref = np.vstack([iface_ab_ref, iface_ag_ref])
            row['irmsd'] = rmsd(iface_combined_gen, iface_combined_ref)
            # LRMSD: align receptor (antibody), measure ligand (antigen) RMSD
            R2, t2 = kabsch(ab_ca_gen, ab_ca_ref)
            ag_ca_gen_aligned = ag_ca_gen @ R2.T + t2
            row['lrmsd'] = rmsd(ag_ca_gen_aligned, ag_ca_ref)

    # DockQ
    if not np.isnan(row['fnat']) and not np.isnan(row['irmsd']) and not np.isnan(row['lrmsd']):
        irmsd_term = 1.0 / (1.0 + (row['irmsd'] / 1.5) ** 2)
        lrmsd_term = 1.0 / (1.0 + (row['lrmsd'] / 8.5) ** 2)
        row['dockq'] = 0.5 * row['fnat'] + 0.5 * 0.5 * (irmsd_term + lrmsd_term)

    # === CAAR (Contact AAR): AAR restricted to native-contact H3 residues ===
    # Contact-H3 residues = H3 residues whose CA is within 5 Å of any AG CA in native
    if len(ref_bb) > 0 and len(ag_ca_ref) > 0 and len(seq_gen) == len(seq_ref):
        # A 5A CA-CA cutoff is too strict and collapses the denominator (measured:
        # 0.71 contacting H3 residues on average, 21 of 35 contexts at zero, leaving
        # CAAR undefined). We use the 5A heavy-atom criterion (the CAPRI convention).
        # ref_h3 / ag_res_ref are lists of (resnum, resname, atoms) tuples.
        def _heavy(at):
            # `at` is a {atom name: np.array(3)} dict (see parse_pdb_chains).
            # Hydrogens have names starting with H, or a digit followed by H.
            out = [c for nm, c in at.items()
                   if not (nm.strip()[:1] == 'H' or
                           (len(nm.strip()) > 1 and nm.strip()[0].isdigit()
                            and nm.strip()[1] == 'H'))]
            return np.asarray(out) if out else np.zeros((0, 3))

        ag_heavy = [_heavy(at) for _, _, at in ag_res_ref]
        ag_heavy = np.concatenate([x for x in ag_heavy if len(x)]) if any(len(x) for x in ag_heavy) else np.zeros((0, 3))
        h3_heavy = [_heavy(at) for _, _, at in ref_h3]
        if len(ag_heavy) and any(len(x) for x in h3_heavy):
            contact_mask = np.array([
                bool(len(hv)) and
                float(np.sqrt(((hv[:, None, :] - ag_heavy[None, :, :]) ** 2).sum(-1)).min()) <= 5.0
                for hv in h3_heavy])
        else:
            ref_h3_ca = ref_bb[:, 1, :]
            d_h3_ag = np.sqrt(((ref_h3_ca[:, None, :] - ag_ca_ref[None, :, :]) ** 2).sum(-1))
            contact_mask = (d_h3_ag.min(axis=1) <= 5.0)
        if contact_mask.any():
            ng = sum(1 for i in range(len(seq_ref)) if contact_mask[i] and seq_gen[i] == seq_ref[i])
            ntot = int(contact_mask.sum())
            row['caar'] = ng / max(ntot, 1)

    # === Epitope F1 ===
    if len(ag_ca_ref) > 0 and len(ag_ca_gen) > 0 and len(ref_bb) > 0 and len(gen_bb) > 0:
        ref_h3_ca = ref_bb[:, 1, :]
        gen_h3_ca = gen_bb[:, 1, :]
        d_ref = np.sqrt(((ref_h3_ca[:, None, :] - ag_ca_ref[None, :, :]) ** 2).sum(-1))
        d_gen = np.sqrt(((gen_h3_ca[:, None, :] - ag_ca_gen[None, :, :]) ** 2).sum(-1))
        epi_ref = (d_ref.min(axis=0) <= 8.0)
        epi_gen = (d_gen.min(axis=0) <= 8.0)
        tp = int((epi_ref & epi_gen).sum())
        fp = int((~epi_ref & epi_gen).sum())
        fn = int((epi_ref & ~epi_gen).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        row['epi_precision'] = prec; row['epi_recall'] = rec
        row['epi_f1'] = 2 * prec * rec / max(prec + rec, 1e-9)

    # === ESM2 PPPL ===
    if compute_ppl and seq_gen:
        try:
            row['ppl'] = esm_pppl(seq_gen, device=esm_device)
        except Exception:
            row['ppl'] = float('nan')

    return row


# ============================================================
# Main loop
# ============================================================

def find_ctx_dirs(compare_root, model):
    model_root = os.path.join(compare_root, model)
    ts_dirs = sorted(glob.glob(os.path.join(model_root, '*/')))
    if not ts_dirs:
        return []
    return sorted(glob.glob(os.path.join(ts_dirs[0], '*_*_*_*_*/')))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--compare-root', required=True)
    p.add_argument('--models', nargs='+', required=True)
    p.add_argument('--out-csv', required=True)
    p.add_argument('--paper-grade-csv', default='',
                   help='Optional: pre-computed paper-grade dG CSV (model,ctx,sample,relaxed_dG)')
    p.add_argument('--with-ppl', action='store_true', help='Compute ESM2 pseudo-perplexity (slow)')
    p.add_argument('--esm-device', default='cuda')
    p.add_argument('--limit-per-model', type=int, default=0)
    args = p.parse_args()

    # Load paper-grade dG lookup
    dg_lookup = {}
    if args.paper_grade_csv and os.path.exists(args.paper_grade_csv):
        with open(args.paper_grade_csv) as f:
            for r in csv.DictReader(f):
                if r.get('stage2') == 'success':
                    try:
                        dg_lookup[(r['model'], r['ctx'], r['sample'])] = float(r['relaxed_dG'])
                    except (ValueError, KeyError):
                        pass
        print(f"[INFO] dG lookup loaded: {len(dg_lookup)} entries", flush=True)

    fieldnames = ['model', 'ctx', 'sample',
                  'aar', 'caar', 'rmsd', 'tm', 'fnat', 'irmsd', 'lrmsd', 'dockq',
                  'epi_f1', 'epi_precision', 'epi_recall',
                  'n_liab', 'ppl', 'dg',
                  'h3_len_gen', 'h3_len_ref', 'h3_seq_gen', 'h3_seq_ref']

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    f_out = open(args.out_csv, 'w', newline='')
    w = csv.DictWriter(f_out, fieldnames=fieldnames, extrasaction='ignore')
    w.writeheader()

    t0 = time.time()
    total_rows = 0
    for model in args.models:
        print(f"\n=== {model} ===", flush=True)
        ctx_dirs = find_ctx_dirs(args.compare_root, model)
        if args.limit_per_model:
            ctx_dirs = ctx_dirs[:args.limit_per_model]

        for ic, cdir in enumerate(ctx_dirs):
            meta_path = os.path.join(cdir, 'metadata.json')
            if not os.path.exists(meta_path): continue
            with open(meta_path) as fm:
                meta = json.load(fm)
            ident = meta['identifier']
            try:
                pdb, H, L, AG = parse_partners(ident)
            except ValueError:
                continue
            item = next((it for it in meta['items'] if it.get('tag') == 'H_CDR3'), None)
            if item is None: continue
            h3_chain = item['residue_first'][0]
            h3_first = int(item['residue_first'][1])
            h3_last = int(item['residue_last'][1])
            ab_chains = [H] + ([L] if L != H else [])
            ref_pdb = os.path.join(cdir, 'reference.pdb')
            if not os.path.exists(ref_pdb): continue

            sample_dir = os.path.join(cdir, 'H_CDR3')
            if not os.path.isdir(sample_dir): continue
            for fn in sorted(os.listdir(sample_dir)):
                if not fn.endswith('.pdb') or fn.startswith('REF'): continue
                sample = fn[:-4]
                sp = os.path.join(sample_dir, fn)
                dg_val = dg_lookup.get((model, ident, sample))
                row = evaluate_sample(sp, ref_pdb, h3_chain, h3_first, h3_last,
                                      ab_chains, AG, dg_value=dg_val,
                                      compute_ppl=args.with_ppl,
                                      esm_device=args.esm_device)
                row['model'] = model
                row['ctx'] = ident
                row['sample'] = sample
                w.writerow(row)
                total_rows += 1
            if (ic + 1) % 10 == 0:
                eta = (len(ctx_dirs) - ic - 1) * (time.time() - t0) / max(ic + 1, 1) / 60
                print(f"  [{ic+1}/{len(ctx_dirs)}] elapsed {(time.time()-t0)/60:.1f}min", flush=True)

    f_out.close()
    print(f"\n[DONE] {total_rows} rows → {args.out_csv} (elapsed {(time.time()-t0)/60:.1f}min)", flush=True)


if __name__ == '__main__':
    main()
