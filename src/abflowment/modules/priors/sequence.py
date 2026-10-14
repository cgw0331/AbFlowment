"""Sequence source distribution for Discrete Flow Matching.

Four modes:

- 'mask' (DiffAb default):
    s_0 = MASK_TOKEN at every position (deterministic absorbing state).

- 'bg_freq' (simple informative):
    s_0 ~ Categorical(p_bg) per residue, where p_bg is natural AA background freq.

- 'germline' (v1, antibody-specific):
    s_0 ~ Categorical(P[chain_type, position]) — chain- and position-specific
    marginal from antibody germline/repertoire statistics. Encodes V-gene
    preferences the model would otherwise learn from scratch.

    *Caveat (AbLang-2):* antibody LMs tend to over-predict germline residues,
    which can suppress nongermline binding-favorable mutations. Use as a soft
    initialization bias only; let downstream NCA-RR move the policy toward
    binding-favorable nongermline residues.

- 'germline_mix' (v2, mixture prior):
    s_0 ~ λ · P_germline(chain, position)  +  (1 - λ) · P_bg
    A residue-level Bernoulli(λ) decides for each position which component
    draws the AA. Same default λ as DEFAULT_GERMLINE_MIX_LAMBDA below.

    Why mixture: pure germline is a strong bias; the mixture keeps germline
    information as the *mean* tendency but reserves a (1-λ) fraction of
    positions for background-sampled tokens — preserves exploration so that
    NCA-RR can still learn nongermline mutations.

    λ → 1.0  : collapses to 'germline'
    λ → 0.0  : collapses to 'bg_freq'
    λ = 0.7 (default) : germline-biased but with ~30% exploration

The germline marginal table is loaded from data_priors/germline_marginal.pt.
Falls back to bg_freq if not built.

Loss remains 20-way Categorical Cross-Entropy on clean target — only the
corruption (source) distribution changes.

Build with: python tools_gw/build_priors.py --sequence
"""
import os
import warnings
import torch


# Location of the prior data (empirical rotation bank, germline marginals).
# Defaults to src/abflowment/data_priors inside this repository.
_PRIOR_DIR = os.environ.get('ABFLOWMENT_PRIORS',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data_priors'))

MASK_TOKEN = 20

# Natural background AA frequencies (UniProt average)
# Index aligns with diffab's residue.py AA enum (0..19)
BG_FREQ = torch.tensor([
    0.0825, 0.0553, 0.0406, 0.0545, 0.0137,  # A R N D C
    0.0393, 0.0675, 0.0707, 0.0227, 0.0596,  # Q E G H I
    0.0966, 0.0584, 0.0242, 0.0386, 0.0470,  # L K M F P
    0.0656, 0.0534, 0.0108, 0.0292, 0.0687,  # S T W Y V
], dtype=torch.float32)

# Default mixture weight for 'germline_mix': probability of drawing from germline marginal.
DEFAULT_GERMLINE_MIX_LAMBDA = 0.7

_GERMLINE_MARGINAL = None
_GERMLINE_PATH = os.path.join(_PRIOR_DIR, 'germline_marginal.pt')

# H3-relative marginal — keyed by (CDR-H3 length L, relative position k)
# Built from native CDR-H3 sequences (Chothia 95..102 incl. icodes).
_H3REL_MARGINAL = None
_H3REL_PATH = os.path.join(_PRIOR_DIR, 'h3rel_germline_marginal.pt')

# H3rel GPU-resident lookup tensor: shape (MAX_L+1, MAX_L+1, 20)
# probs[L, k] = marginal for (L, k) — exact if available, else binned, else global
# Cached per-device.
_H3REL_TABLE_DEV = {}            # device -> (MAX_L+1, MAX_L+1, 20) tensor
_H3REL_MAX_L = 32                 # padding; covers typical CDR-H3 length (≤ ~25)

# Coverage accumulators — populated by germline / germline_mix sampling paths.
# Use get_germline_coverage_stats() / reset_germline_coverage_stats() to read/reset.
_GERMLINE_STATS = {
    'masked_positions': 0,   # total positions corrupted across all calls
    'germline_hits': 0,      # (chain, pos) keys found in marginal
    'bg_fallbacks': 0,       # missing keys → bg_freq used
    'use_germ_count': 0,     # germline_mix: positions where Bernoulli picked germline
}


def reset_germline_coverage_stats():
    """Reset counters (call once at start of training/eval run)."""
    for k in _GERMLINE_STATS:
        _GERMLINE_STATS[k] = 0


def get_germline_coverage_stats() -> dict:
    """Return cumulative stats since last reset.

    Useful keys:
        coverage_pct       = germline_hits / masked_positions
        bg_fallback_pct    = bg_fallbacks / masked_positions
        use_germ_pct       = use_germ_count / masked_positions  (germline_mix only)
    """
    out = dict(_GERMLINE_STATS)
    n = max(out['masked_positions'], 1)
    out['coverage_pct'] = 100.0 * out['germline_hits'] / n
    out['bg_fallback_pct'] = 100.0 * out['bg_fallbacks'] / n
    out['use_germ_pct'] = 100.0 * out['use_germ_count'] / n
    return out


def _load_germline_marginal(path: str = _GERMLINE_PATH):
    """Load germline marginal lookup. Returns dict[(chain, pos)] -> tensor[20]."""
    global _GERMLINE_MARGINAL
    if _GERMLINE_MARGINAL is not None:
        return _GERMLINE_MARGINAL
    if not os.path.exists(path):
        return None
    _GERMLINE_MARGINAL = torch.load(path, map_location='cpu')
    return _GERMLINE_MARGINAL


def _load_h3rel_marginal(path: str = _H3REL_PATH):
    """Load H3-relative marginal. Returns dict with keys 'exact', 'binned', 'global'."""
    global _H3REL_MARGINAL
    if _H3REL_MARGINAL is not None:
        return _H3REL_MARGINAL
    if not os.path.exists(path):
        return None
    _H3REL_MARGINAL = torch.load(path, map_location='cpu')
    return _H3REL_MARGINAL


def _h3rel_length_bin(L: int) -> str:
    if L <= 11: return "short"
    if L <= 15: return "mid"
    return "long"


def _h3rel_rel_bin(k: int, L: int) -> int:
    if L <= 1: return 0
    return min(9, int((k / (L - 1)) * 10))


def _h3rel_lookup(marg: dict, L: int, k: int, device) -> torch.Tensor:
    """Cascading lookup: exact → binned → global → BG_FREQ. Returns tensor[20] on device."""
    if (L, k) in marg["exact"]:
        return marg["exact"][(L, k)].to(device)
    bk = (_h3rel_length_bin(L), _h3rel_rel_bin(k, L))
    if bk in marg["binned"]:
        return marg["binned"][bk].to(device)
    return marg.get("global", BG_FREQ).to(device)


def _build_h3rel_lookup_table(marg: dict, max_L: int = _H3REL_MAX_L) -> torch.Tensor:
    """Precompute (max_L+1, max_L+1, 20) lookup tensor with cascading fallback.

    probs[L, k] = exact[(L,k)] if available, else binned[length_bin(L), rel_bin(k,L)],
    else global, else BG_FREQ.

    All entries (incl. padding L=0 and k≥L) are filled with a valid prob (sum=1)
    so that batch-level torch.multinomial never sees a zero row even at masked-
    out positions. Built once on CPU, then cached per-device.
    """
    g = marg.get("global", BG_FREQ).cpu()
    # Default everywhere to global — guarantees sum=1 at every (L,k), incl. padding
    table = g.view(1, 1, 20).expand(max_L + 1, max_L + 1, 20).contiguous().clone()
    for L in range(1, max_L + 1):
        for k in range(L):
            if (L, k) in marg["exact"]:
                table[L, k] = marg["exact"][(L, k)]
            else:
                bk = (_h3rel_length_bin(L), _h3rel_rel_bin(k, L))
                if bk in marg["binned"]:
                    table[L, k] = marg["binned"][bk]
                # else already global (from default fill)
    return table


def _get_h3rel_table(marg: dict, device) -> torch.Tensor:
    """Get (max_L+1, max_L+1, 20) lookup table on `device`. Built+cached lazily."""
    key = str(device)
    if key not in _H3REL_TABLE_DEV:
        cpu_table = _build_h3rel_lookup_table(marg)
        _H3REL_TABLE_DEV[key] = cpu_table.to(device)
    return _H3REL_TABLE_DEV[key]


def _sample_h3rel_per_position(
    s_1: torch.Tensor,
    is_masked: torch.Tensor,
    mask_generate: torch.Tensor,
    marg: dict,
) -> torch.Tensor:
    """GPU-vectorized H3-relative sampling.

    Strategy:
        1. Compute per-sample H3 length L_h3[n] and per-position relative index k.
        2. Lookup table[L_h3, k]  →  (N, Lmax, 20) prob tensor (single GPU index op).
        3. torch.multinomial(probs.view(-1, 20), 1).view(N, Lmax).

    Only is_masked positions are actually written into `replacement`.
    Coverage stats update is sample-aware but vectorized.
    """
    N, Lmax = s_1.shape
    device = s_1.device

    # Cascading lookup table (cached on device)
    table = _get_h3rel_table(marg, device)              # (max_L+1, max_L+1, 20)
    max_L_table = table.shape[0] - 1

    # Per-sample H3 length (number of generated positions)
    L_h3 = mask_generate.sum(dim=1).clamp(max=max_L_table)   # (N,)

    # Per-position relative index k:
    # For each row n, the k-th generated position has k = cumulative count of mask_generate up to that position - 1.
    # cumsum gives 1-based rank; subtract 1 for 0-based k.
    cum = mask_generate.long().cumsum(dim=1) - 1        # (N, Lmax) — only valid at gen positions
    k_idx = cum.clamp(min=0, max=max_L_table)            # safe index

    # L_h3 broadcast for indexing
    L_b = L_h3.unsqueeze(1).expand(-1, Lmax)             # (N, Lmax)

    # Lookup probs at (L_b[n,j], k_idx[n,j]) → (N, Lmax, 20)
    probs = table[L_b, k_idx]                            # (N, Lmax, 20)

    # Vectorized multinomial — flatten to (N*Lmax, 20), draw 1 per row
    flat_probs = probs.reshape(-1, 20)
    flat_draws = torch.multinomial(flat_probs, 1).squeeze(-1)   # (N*Lmax,)
    draws = flat_draws.view(N, Lmax)                     # (N, Lmax)

    # Build replacement: MASK at non-masked positions (will be ignored by where below),
    # drawn aa where is_masked
    replacement = torch.where(is_masked, draws, torch.full_like(s_1, MASK_TOKEN))

    # Lightweight stats — just total masked positions (skip per-key hit counting
    # in the hot loop; can recompute offline if needed via marg["exact"].keys()).
    _GERMLINE_STATS['masked_positions'] += int(is_masked.sum().item())
    return replacement


def _sample_from_marginal(probs: torch.Tensor, n: int) -> torch.Tensor:
    """Sample n indices from a (20,) probability vector."""
    return torch.multinomial(probs, n, replacement=True)


def _sample_germline_per_position(
    s_1: torch.Tensor,
    is_masked: torch.Tensor,
    chain_nb: torch.Tensor,
    res_nb: torch.Tensor,
    marg: dict,
) -> torch.Tensor:
    """Fill `replacement[i,j]` for is_masked positions using per-(chain, pos) marginal.

    Falls back to BG_FREQ when (chain, pos) key absent in `marg`.
    Updates _GERMLINE_STATS for coverage tracking.
    """
    N, L = s_1.shape
    replacement = torch.full_like(s_1, MASK_TOKEN)
    bg_dev = BG_FREQ.to(s_1.device)
    cn = chain_nb.cpu().numpy()
    rn = res_nb.cpu().numpy()
    ig = is_masked.cpu().numpy()
    n_masked = 0; n_hit = 0; n_fallback = 0
    for i in range(N):
        for j in range(L):
            if not ig[i, j]:
                continue
            n_masked += 1
            key = (int(cn[i, j]), int(rn[i, j]))
            if key in marg:
                probs = marg[key].to(s_1.device)
                n_hit += 1
            else:
                probs = bg_dev
                n_fallback += 1
            replacement[i, j] = torch.multinomial(probs, 1).item()
    _GERMLINE_STATS['masked_positions'] += n_masked
    _GERMLINE_STATS['germline_hits'] += n_hit
    _GERMLINE_STATS['bg_fallbacks'] += n_fallback
    return replacement


def sample_sequence_prior(
    s_1: torch.Tensor,
    mask_generate: torch.Tensor,
    t: torch.Tensor,
    chain_nb: torch.Tensor = None,
    res_nb: torch.Tensor = None,
    mode: str = 'mask',
    germline_mix_lambda: float = DEFAULT_GERMLINE_MIX_LAMBDA,
    strict_germline: bool = False,
    h3rel_marginal_path: str = None,
) -> tuple:
    """Sample corrupted sequence s_t for time t, with informative source distribution.

    Args:
        s_1                  : (N, L) int — clean target AA tokens (0..19)
        mask_generate        : (N, L) bool — residues to design
        t                    : (N,) float — FM time in [0, 1]; mask_prob = (1-t)
        chain_nb             : (N, L) int — chain index per residue (needed for germline modes)
        res_nb               : (N, L) int — residue position per residue (needed for germline modes)
        mode                 : 'mask' | 'bg_freq' | 'germline' | 'germline_mix'
        germline_mix_lambda  : λ in [0, 1] for 'germline_mix' — Bernoulli prob of drawing
                               from germline marginal vs background freq.

    Returns:
        s_t       : (N, L) int — corrupted tokens
        is_masked : (N, L) bool — which positions were corrupted (for loss masking)
    """
    mask_prob = (1.0 - t).clamp(0.0, 1.0)
    rand = torch.rand_like(s_1.float())
    is_masked = (rand < mask_prob[:, None]) & mask_generate

    if mode == 'mask':
        replacement = torch.full_like(s_1, MASK_TOKEN)

    elif mode == 'bg_freq':
        bg = BG_FREQ.to(s_1.device)
        idx = _sample_from_marginal(bg, s_1.numel())
        replacement = idx.view_as(s_1)

    elif mode == 'germline':
        marg = _load_germline_marginal()
        if marg is None or chain_nb is None or res_nb is None:
            msg = (
                f"germline marginal unavailable "
                f"(marg={'loaded' if marg is not None else 'missing'}, "
                f"chain_nb={'present' if chain_nb is not None else 'None'}, "
                f"res_nb={'present' if res_nb is not None else 'None'})"
            )
            if strict_germline:
                raise FileNotFoundError(msg)
            warnings.warn(msg + " → falling back to bg_freq.", RuntimeWarning)
            bg = BG_FREQ.to(s_1.device)
            idx = _sample_from_marginal(bg, s_1.numel())
            replacement = idx.view_as(s_1)
        else:
            replacement = _sample_germline_per_position(
                s_1, is_masked, chain_nb, res_nb, marg
            )

    elif mode == 'germline_mix':
        marg = _load_germline_marginal()
        if marg is None or chain_nb is None or res_nb is None:
            msg = (
                f"germline marginal unavailable for germline_mix mode "
                f"(marg={'loaded' if marg is not None else 'missing'}, "
                f"chain_nb={'present' if chain_nb is not None else 'None'}, "
                f"res_nb={'present' if res_nb is not None else 'None'})"
            )
            if strict_germline:
                raise FileNotFoundError(msg)
            warnings.warn(msg + " → degenerates to bg_freq.", RuntimeWarning)
            bg = BG_FREQ.to(s_1.device)
            idx = _sample_from_marginal(bg, s_1.numel())
            replacement = idx.view_as(s_1)
        else:
            # Two parallel draws: germline_replacement and bg_replacement.
            # Per position, Bernoulli(λ) selects which to use.
            germ_repl = _sample_germline_per_position(
                s_1, is_masked, chain_nb, res_nb, marg
            )
            bg = BG_FREQ.to(s_1.device)
            bg_idx = _sample_from_marginal(bg, s_1.numel()).view_as(s_1)
            mix_lambda = float(germline_mix_lambda)
            assert 0.0 <= mix_lambda <= 1.0, \
                f"germline_mix_lambda must be in [0, 1], got {mix_lambda}"
            use_germ = (torch.rand_like(s_1.float()) < mix_lambda)
            # Track actual germline component usage (within is_masked positions only)
            _GERMLINE_STATS['use_germ_count'] += int((use_germ & is_masked).sum().item())
            replacement = torch.where(use_germ, germ_repl, bg_idx)

    elif mode == 'h3rel_germline_mix':
        marg = _load_h3rel_marginal(h3rel_marginal_path or _H3REL_PATH)
        if marg is None:
            msg = (
                f"h3rel marginal unavailable at {h3rel_marginal_path or _H3REL_PATH}"
            )
            if strict_germline:
                raise FileNotFoundError(msg)
            warnings.warn(msg + " → falling back to bg_freq.", RuntimeWarning)
            bg = BG_FREQ.to(s_1.device)
            idx = _sample_from_marginal(bg, s_1.numel())
            replacement = idx.view_as(s_1)
        else:
            # Two parallel draws — H3rel and bg — selected per-position by Bernoulli(λ)
            germ_repl = _sample_h3rel_per_position(s_1, is_masked, mask_generate, marg)
            bg = BG_FREQ.to(s_1.device)
            bg_idx = _sample_from_marginal(bg, s_1.numel()).view_as(s_1)
            mix_lambda = float(germline_mix_lambda)
            assert 0.0 <= mix_lambda <= 1.0, \
                f"germline_mix_lambda must be in [0, 1], got {mix_lambda}"
            use_germ = (torch.rand_like(s_1.float()) < mix_lambda)
            _GERMLINE_STATS['use_germ_count'] += int((use_germ & is_masked).sum().item())
            replacement = torch.where(use_germ, germ_repl, bg_idx)

    else:
        raise ValueError(f"unknown sequence prior mode: {mode}")

    # Apply: replace masked positions with `replacement`
    s_t = torch.where(is_masked, replacement, s_1)
    # Non-generate positions kept as original
    s_t = torch.where(mask_generate, s_t, s_1)
    return s_t, is_masked


# ===================================================================
# Marginal builder helper
# ===================================================================

def build_germline_marginal_from_csv(training_csv: str, out_path: str,
                                     pseudocount: float = 1.0):
    """Build per-position germline marginal P(aa | chain, position) from training CSV.

    Iterates training.csv rows, parses each sample's H3 (or full sequence)
    aligned by chain_nb + res_nb, accumulates counts, normalizes, saves.

    Args:
        training_csv : path to nca_dataset training CSV (cols: chain_nb tensor, ...)
        out_path     : .pt to save dict[(chain, pos)] -> tensor(20,)
        pseudocount  : Dirichlet smoothing
    """
    raise NotImplementedError(
        "Use tools_gw/build_priors.py which traverses by_context candidates.csv "
        "to build per-position H3 marginal from training data."
    )
