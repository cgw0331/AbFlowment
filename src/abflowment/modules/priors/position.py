"""Position source distribution for Flow Matching.

Two modes:

- 'centroid' (current/default):
    p_avg = mean(all NON-CDR residues' Cα)
    x_0 ~ N(p_avg, I) + p_avg

    Problem: includes antigen body, which can drag p_avg 5-30 Å away
    from the actual CDR location.

- 'anchor' (proposed):
    anchor_mask = residues immediately adjacent (sequence-wise, same chain)
                  to ANY mask_generate position, excluding mask_generate.
    p_avg_per_sample = mean(p[anchor_mask])
    x_0 ~ N(p_avg, I) + p_avg

    Works for any CDR (H1, H2, H3, L1, L2, L3) or multi-CDR design.
    Falls back to centroid if no anchor found (e.g., whole-Fv design).

The anchor is computed at runtime from `mask_generate` + `chain_nb`, so no
precomputed data is needed.
"""
import torch


def _compute_anchor_mask(mask_generate: torch.Tensor, chain_nb: torch.Tensor) -> torch.Tensor:
    """Return (N, L) bool mask of residues immediately adjacent to any mask_generate position.

    Args:
        mask_generate: (N, L) bool — residues to design
        chain_nb:      (N, L) int  — chain index per residue (must not cross chain boundary)

    Returns:
        (N, L) bool — anchors (non-generate, immediately adjacent to generate, same chain)
    """
    # Shift mask_generate one position left/right
    shifted_left  = torch.roll(mask_generate, shifts=1,  dims=-1)   # neighbor on left side
    shifted_right = torch.roll(mask_generate, shifts=-1, dims=-1)   # neighbor on right side

    # Same-chain check
    same_chain_left  = chain_nb == torch.roll(chain_nb, shifts=1,  dims=-1)
    same_chain_right = chain_nb == torch.roll(chain_nb, shifts=-1, dims=-1)

    # roll wraps — zero out boundary cases at first/last index
    same_chain_left[..., 0]   = False
    same_chain_right[..., -1] = False

    # Anchor = non-generate AND adjacent to generate AND same chain
    anchor = (~mask_generate) & (
        (shifted_left  & same_chain_left)
      | (shifted_right & same_chain_right)
    )
    return anchor


def sample_position_prior(
    p_0: torch.Tensor,
    mask_generate: torch.Tensor,
    chain_nb: torch.Tensor,
    valid_mask: torch.Tensor,
    mode: str = 'centroid',
    scale: float = 1.0,
) -> torch.Tensor:
    """Sample the FM source position state x_0 (normalized space).

    Args:
        p_0           : (N, L, 3) normalized Cα coords of the input pose (target side)
        mask_generate : (N, L) bool — residues to design
        chain_nb      : (N, L) int
        valid_mask    : (N, L) bool — residues with valid coords (not padding)
        mode          : 'centroid' (current) or 'anchor' (proposed)

    Returns:
        x_0n : (N, L, 3) sampled source position. For non-generate positions,
               returns the original p_0 (handled by caller via where(mask_generate)).
    """
    N, L, _ = p_0.shape

    if mode == 'centroid':
        # === current implementation ===
        context_mask = valid_mask & ~mask_generate
        ctx_f = context_mask.float()
        p_avg = (p_0 * ctx_f[..., None]).sum(dim=1) / ctx_f.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        # → (N, 3) one centroid per sample

    elif mode == 'anchor':
        # === proposed: anchor-flanking centroid ===
        anchor_mask = _compute_anchor_mask(mask_generate, chain_nb) & valid_mask
        anchor_f = anchor_mask.float()
        sum_anchor = anchor_f.sum(dim=1)   # (N,)
        # Fall back to centroid if no anchor found (e.g., whole-chain design)
        has_anchor = sum_anchor > 0
        p_avg_anchor = (p_0 * anchor_f[..., None]).sum(dim=1) / sum_anchor.clamp(min=1.0).unsqueeze(-1)

        # Fallback
        context_mask = valid_mask & ~mask_generate
        ctx_f = context_mask.float()
        p_avg_centroid = (p_0 * ctx_f[..., None]).sum(dim=1) / ctx_f.sum(dim=1).clamp(min=1.0).unsqueeze(-1)

        p_avg = torch.where(has_anchor.unsqueeze(-1), p_avg_anchor, p_avg_centroid)  # (N, 3)

    else:
        raise ValueError(f"unknown position prior mode: {mode}")

    # Sample x_0n: Gaussian centered at p_avg
    # scale: variance multiplier at inference; the default 1.0 matches training.
    # Our sample diversity (CDR-H3 Ca RMSD between designs) is 1.92 A against
    # DiffAb's 3.26 A, which narrows the best-of-k search. This knob tests whether
    # widening the prior raises diversity without retraining.
    p_0n = float(scale) * torch.randn_like(p_0) + p_avg[:, None, :]
    return p_0n


# ---------------------------------------------------------------------------
# anchor_ag - antigen-aware anchor prior (added 2026-10-07)
# ---------------------------------------------------------------------------
# The existing 'anchor' mode places an isotropic unit Gaussian at the midpoint of
# the anchor residues flanking H3 (with position_scale=10, sigma = 10 A in real
# space). Measured over 15 screened contexts, this prior misses the target
# distribution in two ways.
#
#   1) The centre is off by 6.4 A. The centroid of the native H3 Ca atoms sits
#      6.4 A from the anchor midpoint, toward the antigen (-4.1 to -8.2 A in all
#      15 contexts, consistent in sign). The anchor midpoint is 12.71 A from the
#      antigen while the native H3 Ca atoms come within 3.86 A.
#   2) Sigma is 2.5x too wide: the native H3 Ca atoms spread by 5.50 A RMS while
#      the prior uses 10 A.
#
# The model therefore has to learn a large systematic displacement, and it
# overshoots. Measured: the median shortest H3 Ca-antigen distance of the raw
# designs is 1.55 A for Base (native 3.56 A). An ablation isolates the position
# prior as the cause (Plain 2.06 -> PosInit 1.61).
#
# Candidate priors were screened on two axes, distance to the native distribution
# and the fraction of samples inside the antigen (prior_clash_probe /
# prior_design scripts):
#
#   prior                              prior->native   inside antigen
#   anchor sigma10 (existing)               13.56 A      7.4%
#   anchor + 6 A outward                    15.66 A      2.6%   <- worse; wrong direction
#   anchor + 6.4 inward, sigma10            12.96 A     17.6%
#   anchor + 6.4 inward, sigma5.5            6.87 A      14.4%
#   anchor + 6.4 inward, sigma4              5.22 A      10.8%
#   anchor + 6.4 inward, sigma4  + push      5.22 A       1.2%  <- adopted
#   anchor + 6.4 inward, sigma5.5 + push     6.87 A       3.0%  <- diversity-preserving variant
#
# The push radius is 5.0 A, measured to antigen Ca atoms. The mean shortest
# native H3 Ca to antigen Ca distance is 5.30 A, so a slightly smaller radius
# avoids pushing samples too far.

def _antigen_centroid(p_0, fragment_type, valid_mask, antigen_id=3):
    """(N,3) centroid of the antigen Ca atoms; falls back to the context centroid
    instead of NaN when there is no antigen."""
    ag = (fragment_type == antigen_id) & valid_mask
    agf = ag.float()
    s = agf.sum(dim=1)                                    # (N,)
    cen_ag = (p_0 * agf[..., None]).sum(dim=1) / s.clamp(min=1.0).unsqueeze(-1)
    ctxf = valid_mask.float()
    cen_ctx = (p_0 * ctxf[..., None]).sum(dim=1) / ctxf.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
    return torch.where((s > 0).unsqueeze(-1), cen_ag, cen_ctx), ag


def sample_position_prior_ag(
    p_0,
    mask_generate,
    chain_nb,
    valid_mask,
    fragment_type,
    position_scale=10.0,
    d_in=6.4,
    sigma=4.0,
    r_clash=5.0,
    push_iters=6,
    antigen_id=3,
):
    """Antigen-aware anchor prior. All arguments are in Angstroms and are
    normalized internally.

    center = anchor midpoint + d_in * (unit vector toward the antigen)
    x_0    ~ N(center, (sigma/scale)^2 I)
    Samples closer than r_clash to an antigen Ca are then pushed outward.
    """
    scale = float(position_scale)
    d_n, s_n, r_n = d_in / scale, sigma / scale, r_clash / scale

    anchor_mask = _compute_anchor_mask(mask_generate, chain_nb) & valid_mask
    af = anchor_mask.float()
    n_anchor = af.sum(dim=1)
    p_anchor = (p_0 * af[..., None]).sum(dim=1) / n_anchor.clamp(min=1.0).unsqueeze(-1)

    ctxf = (valid_mask & ~mask_generate).float()
    p_ctx = (p_0 * ctxf[..., None]).sum(dim=1) / ctxf.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
    p_avg = torch.where((n_anchor > 0).unsqueeze(-1), p_anchor, p_ctx)   # (N,3)

    cen_ag, ag_mask = _antigen_centroid(p_0, fragment_type, valid_mask, antigen_id)
    v_in = cen_ag - p_avg
    nv = v_in.norm(dim=-1, keepdim=True)
    # With no antigen, or when the two centres coincide, do not shift (behaves
    # exactly like the existing anchor mode)
    v_in = torch.where(nv > 1e-6, v_in / nv.clamp(min=1e-6), torch.zeros_like(v_in))
    center = p_avg + d_n * v_in                                          # (N,3)

    x = center[:, None, :] + s_n * torch.randn_like(p_0)                 # (N,L,3)

    if push_iters > 0 and r_n > 0:
        # Antigen Ca coordinates; non-antigen positions are replaced by a very
        # distant value so they drop out of the minimum.
        far = torch.full_like(p_0, 1e4)
        ag_pos = torch.where(ag_mask[..., None], p_0, far)                # (N,L,3)
        has_ag = ag_mask.any(dim=1)                                       # (N,)
        for _ in range(int(push_iters)):
            d = torch.cdist(x, ag_pos)                                    # (N,L,L)
            dmin, idx = d.min(dim=-1)                                     # (N,L)
            bad = (dmin < r_n) & mask_generate & has_ag[:, None]
            if not bool(bad.any()):
                break
            near = torch.gather(ag_pos, 1, idx[..., None].expand(-1, -1, 3))
            u = x - near
            un = u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            x = torch.where(bad[..., None], near + u / un * (r_n * 1.05), x)

    return x
