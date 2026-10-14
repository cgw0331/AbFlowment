#!/usr/bin/env python
"""Split the RAbD benchmark contexts by whether the training set contains the same
CDR-H3 sequence.

The default input is RAbD58; this script is the 58 -> 25 step of Section 4.1.
Passing `--base rabd35` reproduces the 35 -> 15 split of the earlier manuscript.

Why this is needed
-----------
Stage-1 training excludes the 58 RAbD58 PDBs by PDB ID
(`data/benchmarks/rabd/RAbD58_exclude.json`: entry_ids 58, pdb_ids 58).
but the same antibody is deposited under several IDs. 1n8z, for instance, is
trastuzumab/HER2: excluding 1n8z alone leaves 3be1, 6bgt and 7mn8 (same ERBB2
antigen) together with 1fvc, 6bi2, 6bae and others - 29 PDBs across 38 entries -
in the training set. The model sees that context's native CDR-H3 `WGGDGFYAMDY`
38 times during training.

The cluster split does not catch this: `TEST_ANTIGENS` holds only 5 antigens, so
only 10 test-relevant clusters are formed.

What this does
-------------
1. Rebuild the actual train split (cluster split plus the exclude list).
2. For each context in the input set, check whether its native H3 string occurs
   in that split under a different PDB ID.
3. Split into contaminated (present) and clean (absent), and save as JSON.

Outputs (default, --base rabd58):
  ABFLOWMENT_WORK/rabd_clean25.json   the 25 clean contexts (the evaluation set)
  ABFLOWMENT_WORK/clean25.idx         the same list, one per line (for id_list_path)
  ABFLOWMENT_WORK/subsets_h3dup_rabd58.json   the full evidence (clean/dup/overlaps)
"""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_CODE     model and training code root
#   ABFLOWMENT_DATA     processed SAbDab data and benchmark files
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_CODE = _os.environ.get('ABFLOWMENT_CODE', '/home/jovyan/AbFlowment/nca_fmAb_prior/diffab_cohesive_embed')
ABFLOWMENT_DATA = _os.environ.get('ABFLOWMENT_DATA', '/home/jovyan/AbFlowment/nca_fmAb/diffab_cohesive_embed')
ABFLOWMENT_WORK = _os.environ.get('ABFLOWMENT_WORK', '/home/jovyan/AbFlowment/acm_sac')
import collections, csv, json, os, re, sys

GEN = ABFLOWMENT_CODE + '/'
POOL = ABFLOWMENT_DATA + '/data/single_round_NCA/ctx_class_4tier_v4_clean.csv'
RABD35 = ABFLOWMENT_WORK + '/rabd35.json'
# The exclude file already holds the RAbD58 context list (58 entry_ids).
RABD58_EXCLUDE = GEN + 'data/benchmarks/rabd/RAbD58_exclude.json'

BASES = {
    'rabd58': dict(n=58, n_clean=25,
                   out='subsets_h3dup_rabd58.json',
                   idx='clean25.idx', clean_json='rabd_clean25.json'),
    'rabd35': dict(n=35, n_clean=15,
                   out='subsets_h3dup_20261007.json',
                   idx='clean15.idx', clean_json=None),
}
RABD58_IDX = _os.environ.get('ABFLOWMENT_RABD58_IDX',
                             ABFLOWMENT_WORK + '/RAbD58.idx')


def load_cdr_fasta(path):
    """entry_id -> CDR-H3 sequence, over the full preprocessed entry set."""
    out = {}
    hid = None
    for ln in open(path):
        ln = ln.strip()
        if ln.startswith('>'):
            hid = ln[1:]
        elif hid:
            out[hid] = ln
            hid = None
    return out


def reconstruct_train_split():
    """Reproduce _load_split + _apply_exclude from diffab/datasets/sabdab.py."""
    id2cl = {}
    for ln in open(GEN + 'data/processed/cluster_result_cluster.tsv'):
        p = ln.split()
        if len(p) == 2:
            id2cl[p[1]] = p[0]

    src = open(GEN + 'diffab/datasets/sabdab.py').read()
    m = re.search(r'TEST_ANTIGENS\s*=\s*\[(.*?)\]', src, re.S)
    test_ag = {a or b for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", m.group(1))}

    agname = collections.defaultdict(set)
    with open(GEN + 'data/sabdab_summary_all.tsv') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            pdb = (r.get('pdb') or '').strip().lower()
            ag = (r.get('antigen_name') or '').strip().lower()
            if pdb and ag:
                agname[pdb].add(ag)

    h3 = load_cdr_fasta(GEN + 'data/processed/cdr_sequences.fasta')
    ids = list(h3)

    def is_test(eid):
        return bool(agname.get(eid.split('_')[0].lower(), set()) & test_ag)

    ids_test = [i for i in ids if is_test(i)]
    test_clusters = {id2cl[i] for i in ids_test if i in id2cl}

    ex = json.load(open(GEN + 'data/benchmarks/rabd/RAbD58_exclude.json'))
    ex_entry = set(ex['entry_ids'])
    ex_pdb = {p.lower() for p in ex['pdb_ids']}

    train = [i for i in ids
             if i in id2cl and id2cl[i] not in test_clusters
             and i not in ex_entry and i.split('_')[0].lower() not in ex_pdb]
    return train, h3, test_ag, test_clusters, ex_pdb


def load_base(name):
    """Return the list of contexts to split."""
    if name == 'rabd58':
        return sorted(json.load(open(RABD58_EXCLUDE))['entry_ids'])
    if name == 'rabd35':
        return sorted(json.load(open(RABD35)))
    raise SystemExit(f'unknown base: {name} (rabd58 | rabd35)')


def main():
    base = 'rabd58'
    if '--base' in sys.argv:
        base = sys.argv[sys.argv.index('--base') + 1]
    cfg = BASES.get(base)
    if cfg is None:
        raise SystemExit(f'unknown base: {base} (rabd58 | rabd35)')
    rabd35 = load_base(base)
    if len(rabd35) != cfg['n']:
        raise SystemExit(f"{base}: got {len(rabd35)} contexts, expected {cfg['n']}")
    OUT = ABFLOWMENT_WORK + '/' + cfg['out']
    train, h3, test_ag, test_clusters, ex_pdb = reconstruct_train_split()

    by_seq = collections.defaultdict(list)
    for i in train:
        by_seq[h3[i]].append(i)

    clean, dup, detail = [], [], {}
    for ctx in rabd35:
        seq = h3.get(ctx)
        if seq is None:
            raise SystemExit(f'{ctx}: CDR-H3 sequence not found in the preprocessed set')
        pdb = ctx.split('_')[0].lower()
        hits = [i for i in by_seq.get(seq, []) if i.split('_')[0].lower() != pdb]
        detail[ctx] = {'h3': seq, 'len': len(seq), 'n_dup_entries': len(hits),
                       'n_dup_pdbs': len({i.split('_')[0].lower() for i in hits}),
                       'dup_entries': sorted(hits)}
        (dup if hits else clean).append(ctx)

    # The same check against the Stage-2 alignment pool (reported for reference;
    # the pool only supplies dG rewards, so the implication differs)
    pool_dup = {}
    if os.path.exists(POOL):
        pool_ctx = {r['sabdab_id'] for r in csv.DictReader(open(POOL))}
        r35_pdb = {c.split('_')[0].lower() for c in rabd35}
        seq2ctx = collections.defaultdict(list)
        for c in rabd35:
            seq2ctx[h3[c]].append(c)
        for pc in pool_ctx:
            s = h3.get(pc)
            if s in seq2ctx and pc.split('_')[0].lower() not in r35_pdb:
                for c in seq2ctx[s]:
                    pool_dup.setdefault(c, []).append(pc)

    obj = {
        'generated': '2026-10-07',
        'script': os.path.abspath(__file__),
        'base': base,
        'n_base': len(rabd35),
        'definition': (f"clean = {base} context whose native CDR-H3 string does not "
                       "appear anywhere in the reconstructed Stage-1 train split "
                       "under a different PDB ID"),
        'train_split_size': len(train),
        'test_antigens': sorted(test_ag),
        'n_test_relevant_clusters': len(test_clusters),
        'clean': clean,
        'dup': dup,
        'detail': detail,
        'stage2_pool_dup': {k: sorted(v) for k, v in sorted(pool_dup.items())},
    }
    json.dump(obj, open(OUT, 'w'), indent=1)

    print(f'train split rebuilt: {len(train)} entries')
    print(f'{len(test_ag)} TEST_ANTIGENS -> {len(test_clusters)} test-relevant clusters')
    print(f'contaminated {len(dup)} / clean {len(clean)}  (of {len(rabd35)})')
    print()
    print(f"{'ctx':<14}{'len':>4}{'dup PDB':>9}{'dup entry':>11}  top hits")
    for c in rabd35:
        d = detail[c]
        tag = ','.join(x.split('_')[0] for x in d['dup_entries'][:4]) or '-'
        print(f"{c:<14}{d['len']:>4}{d['n_dup_pdbs']:>9}{d['n_dup_entries']:>11}  {tag}")
    print()
    print(f'{base} contexts whose H3 also occurs in the Stage-2 pool: {len(pool_dup)} / {len(rabd35)}')
    print(f'-> {OUT}')

    # Also write the two formats the evaluation consumes directly.
    idx_path = ABFLOWMENT_WORK + '/' + cfg['idx']
    with open(idx_path, 'w') as fh:
        fh.write('\n'.join(clean) + '\n')
    print(f'-> {idx_path}')
    if cfg['clean_json']:
        cj = ABFLOWMENT_WORK + '/' + cfg['clean_json']
        json.dump(clean, open(cj, 'w'), indent=1)
        print(f'-> {cj}')

    if len(clean) != cfg['n_clean']:
        print(f"warning: {len(clean)} clean contexts; the paper reports {cfg['n_clean']}.", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
