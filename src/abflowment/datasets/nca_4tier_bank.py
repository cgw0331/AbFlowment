"""NCA 4-tier BANK dataset.

Per-ctx stratified random subsampling with class-specific K_pos / K_neg:
    Class A:  K_pos=6, K_neg=2   (positive≥18 + negative≥6)
    Class S:  K_pos=6, K_neg=2   (positive≥6 + negative≥2)
    Class S2: K_pos=5, K_neg=3   (positive=5; pos fixed, neg random)
    Class S3: K_pos=4, K_neg=4   (positive=4; pos fixed, neg random)

Each __getitem__ returns K=K_pos+K_neg listwise candidates, randomly drawn each
epoch from the ctx's positive/negative pools. Sample provenance covers all
paper-grade dG sources (R1/R2/pilot/main) integrated by
tools_gw/round/build_integrated_sample_pool.py.

Drop-in compatible with the existing train_round_nca.py interface — returns
'context_id', 'candidates' (list of structures), 'metrics' dict with
'relaxed_dG' / 'ddG'.
"""
import csv
import json
import pickle
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from ._base import register_dataset
from .nca_bank import NCASampleBankDataset, preprocess_nca_candidate_structure


@register_dataset('nca_4tier_bank')
class NCA4TierBankDataset(NCASampleBankDataset):
    """4-tier BANK with per-ctx class-specific K_pos/K_neg random subsampling.

    Config:
        csv_path        : ctx_class_4tier_v3.csv   (sabdab_id, class, K_pos, K_neg)
        pool_path       : integrated_sample_pool.pkl  (per-ctx sample pool)
        split           : 'train' | 'val' | 'all'
        split_seed      : int (default 2026)
        val_ratio       : float (default 0.05)
        cache_dir       : Path for per-candidate cache (default: pool dir/_nca4t_cache)
        transform       : (optional, applied to each candidate structure)

    Epoch randomness:
        Each __getitem__ call draws fresh K_pos positives + K_neg negatives.
        For reproducibility across val passes, use a seeded RNG keyed on
        (ctx_id, epoch).  Trainer should call .set_epoch(epoch) before iterating.
    """

    def __init__(self, cfg, transform=None):
        # Intentionally do NOT call super().__init__ — different bookkeeping
        Dataset.__init__(self)
        self.csv_path = Path(cfg.csv_path)
        self.pool_path = Path(cfg.pool_path)
        self.split = cfg.get('split', 'train')
        self.split_seed = int(cfg.get('split_seed', 2026))
        self.val_ratio = float(cfg.get('val_ratio', 0.05))
        default_cache = self.pool_path.parent / '_nca4t_cache'
        self.cache_dir = Path(cfg.get('cache_dir', str(default_cache)))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.transform = transform
        # reward_mode: 'ddg' | 'dg' | 'hybrid'
        #   - 'ddg':    teacher reward = -ΔΔG / β
        #   - 'dg':     teacher reward = -ΔG  / β
        #   - 'hybrid': teacher reward = -ΔG/β + λ_sign · sign(-ΔΔG)
        #     mapped via ddaffinity_ddg_mean = ΔG - λ_sign·β·sign(-ΔΔG)
        self.reward_mode = str(cfg.get('reward_mode', 'ddg')).lower()
        self.lambda_sign = float(cfg.get('lambda_sign', 0.5))
        self.hybrid_beta = float(cfg.get('hybrid_beta', 30.0))

        # epoch counter for deterministic-but-varying subsampling per epoch
        self._epoch = 0

        # 1. Load ctx list (class A/S/S2/S3 with K_pos/K_neg)
        ctx_meta = []
        with open(self.csv_path, newline='') as f:
            for r in csv.DictReader(f):
                ctx_meta.append({
                    'context_id': r['context_id'],     # e.g. '1adq__HH__LL__AGA'
                    'sabdab_id':  r['sabdab_id'],      # e.g. '1adq_H_L_A'   ← key into pool
                    'cls':        r['class'],
                    'K_pos':      int(r['K_pos']),
                    'K_neg':      int(r['K_neg']),
                })
        print(f"[NCA4Tier] loaded {len(ctx_meta)} ctx from {self.csv_path}")

        # 2. Load integrated sample pool
        with open(self.pool_path, 'rb') as f:
            self.pool = pickle.load(f)
        print(f"[NCA4Tier] loaded {len(self.pool)} ctx in pool from {self.pool_path}")

        # 3. Per-ctx split positive / negative pools
        kept_ctx = []
        for m in ctx_meta:
            sid = m['sabdab_id']
            if sid not in self.pool:
                continue
            samples = self.pool[sid]['samples']
            positives = [s for s in samples if s['ddG'] < 0]
            negatives = [s for s in samples if s['ddG'] > 0]
            if len(positives) < m['K_pos'] or len(negatives) < m['K_neg']:
                # Drop ctx that can't even satisfy K_pos/K_neg
                continue
            m['positives'] = positives
            m['negatives'] = negatives
            m['ref_dG']    = self.pool[sid]['ref_dG']
            kept_ctx.append(m)
        print(f"[NCA4Tier] ctx satisfying K_pos/K_neg: {len(kept_ctx)} / {len(ctx_meta)}")

        # Drop reasons summary
        by_cls = {}
        for m in kept_ctx:
            by_cls.setdefault(m['cls'], 0)
            by_cls[m['cls']] += 1
        print(f"[NCA4Tier] per-class: {by_cls}")

        # 4. Train / val split (deterministic)
        rng = random.Random(self.split_seed)
        sorted_ctx = sorted(kept_ctx, key=lambda m: m['sabdab_id'])
        rng.shuffle(sorted_ctx)
        n_val = max(1, int(round(len(sorted_ctx) * self.val_ratio)))
        if self.split == 'train':
            sorted_ctx = sorted_ctx[n_val:]
        elif self.split == 'val':
            sorted_ctx = sorted_ctx[:n_val]
        elif self.split in ('all', 'full'):
            pass
        else:
            raise ValueError(f"unknown split: {self.split}")

        self.contexts = sorted_ctx
        print(f"[NCA4Tier] split={self.split} → {len(self.contexts)} ctx")

    def set_epoch(self, epoch: int):
        """Call from trainer before iterating to vary subsample per epoch."""
        self._epoch = int(epoch)

    def __len__(self):
        return len(self.contexts)

    def _cache_path(self, ctx_id: str, sample_id: str, source: str) -> Path:
        key = f"{ctx_id}__{source}__{sample_id}".replace('/', '_')
        return self.cache_dir / f'{key}.pt'

    def _load_candidate(self, ctx_id: str, sample: dict):
        """Load (and cache) a single candidate structure from rosetta_pdb.

        Returns dict with 'aa' tensor on success; returns None on any failure
        (bad PDB, transform fails, missing 'aa' after transform).
        """
        cache = self._cache_path(ctx_id, sample['sample_id'], sample['source'])
        if cache.exists():
            try:
                cached = torch.load(cache, map_location='cpu')
                if isinstance(cached, dict) and 'aa' in cached:
                    return cached
                # Stale cache from a previous failed transform — re-process below
            except Exception:
                pass  # fall through to re-process

        pdb_path = sample['rosetta_pdb']
        partners = sample.get('partners', '')
        if '_' in partners:
            ab = partners.split('_')[0]
            heavy_id = ab[0] if ab else 'H'
        else:
            heavy_id = 'H'

        try:
            structure = preprocess_nca_candidate_structure({
                'id':         f"{ctx_id}_{sample['source']}_{sample['sample_id']}",
                'pdb_path':   pdb_path,
                'heavy_id':   heavy_id,
            })
            if structure is None:
                return None
            if self.transform is not None:
                structure = self.transform(structure)
            if not isinstance(structure, dict) or 'aa' not in structure:
                return None
            structure['candidate_id'] = cache.stem
            structure['context_id']   = ctx_id
            torch.save(structure, cache)
            return structure
        except Exception:
            return None

    def __getitem__(self, idx):
        m = self.contexts[idx]
        # Per-epoch deterministic-but-varying RNG: hash(ctx_id) ⊕ epoch
        seed = (hash(m['sabdab_id']) ^ (self._epoch * 2654435761)) & 0xFFFFFFFF
        rng = random.Random(seed)

        # Retry loop: drop bad candidates and resample until we get K_pos + K_neg valid ones,
        # or fall through to the next ctx if the pool is too noisy.
        for attempt in range(6):
            pos_pool_ok = list(m['positives'])
            neg_pool_ok = list(m['negatives'])
            if len(pos_pool_ok) < m['K_pos'] or len(neg_pool_ok) < m['K_neg']:
                break  # can't satisfy K, give up on this ctx
            rng_attempt = random.Random((seed + attempt * 0x9E3779B9) & 0xFFFFFFFF)
            pos_pick = rng_attempt.sample(pos_pool_ok, m['K_pos'])
            neg_pick = rng_attempt.sample(neg_pool_ok, m['K_neg'])
            picks = pos_pick + neg_pick
            picks.sort(key=lambda s: s['ddG'])
            candidates = [self._load_candidate(m['sabdab_id'], s) for s in picks]
            if all(c is not None for c in candidates):
                break  # success
        else:
            candidates = [None]  # exhausted retries
        if any(c is None for c in candidates):
            # fall back to the next ctx (skip this one this iteration)
            return self.__getitem__((idx + 1) % len(self.contexts))

        # Metrics tensors (K=8)
        dgs  = torch.tensor([s['relaxed_dG'] for s in picks], dtype=torch.float)
        ddgs = torch.tensor([s['ddG']        for s in picks], dtype=torch.float)

        # reward_mode-dependent value mapped into trainer's `ddaffinity_ddg_mean` field
        # (trainer computes reward = -ddaff / beta_dG_scale, so we pre-encode the desired reward)
        if self.reward_mode == 'ddg':
            ddaff_mapped = ddgs                                                                 # → reward = -ΔΔG/β
        elif self.reward_mode == 'dg':
            ddaff_mapped = dgs                                                                  # → reward = -ΔG/β
        elif self.reward_mode == 'hybrid':
            # reward = -ΔG/β + λ_sign · sign(-ΔΔG)
            # equivalently ddaff_mapped = ΔG - λ_sign·β·sign(-ΔΔG)
            sign_neg_ddg = torch.where(ddgs < 0, torch.ones_like(ddgs), -torch.ones_like(ddgs))
            ddaff_mapped = dgs - self.lambda_sign * self.hybrid_beta * sign_neg_ddg
        else:
            raise ValueError(f"unknown reward_mode: {self.reward_mode}")

        nan_t = torch.full((len(picks),), float('nan'))
        metrics = {
            'relaxed_dG':            dgs,
            'ddG':                   ddgs,
            'ddaffinity_ddg_mean':   ddaff_mapped,
            # Trainer-required fields disabled via coef=0 in config (filled with NaN → finite_fill=0)
            'contact_recovery':      nan_t.clone(),
            'mean_min_ag':           nan_t.clone(),
            'ref_mean_min_ag':       nan_t.clone(),
            'interface_clash_score': nan_t.clone(),
            'esm2_pppl':             nan_t.clone(),
            'gravy':                 nan_t.clone(),
            'aromaticity':           nan_t.clone(),
            'abs_net_charge':        nan_t.clone(),
            'abs_pi7':               nan_t.clone(),
        }

        return {
            'context_id':   m['sabdab_id'],
            'cls':          m['cls'],
            'K_pos':        m['K_pos'],
            'K_neg':        m['K_neg'],
            'candidate_ids': [f"{s['source']}_{s['sample_id']}" for s in picks],
            'candidates':   candidates,
            'metrics':      metrics,
            'sample_idx':   torch.arange(len(picks), dtype=torch.long),
            'ref_dG':       float(m['ref_dG']),
        }
