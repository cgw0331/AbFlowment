"""Rotation source distribution for Flow Matching.

Three modes:

- 'uniform' (DiffAb default):
    R_init ~ Uniform SO(3) per residue.

- 'ramachandran' (v1, empirical-bank):
    Each residue draws R_init = bank[k] where bank holds local-frame rotations
    extracted from natural antibody backbones (Cα-N/Cα-C frames). Discrete,
    point-mass on observed rotations — captures Ramachandran-mode statistics
    *indirectly* via the empirical marginal of (PDB-frame) residue rotations.

- 'ramachandran_so3' (v2, Ramachandran-inspired empirical SO(3) prior):
    Continuous SO(3) prior whose density concentrates on the empirical bank.
    Implementation (right / local perturbation on SO(3)):

        1. Pick an empirical mean rotation R_bank[k]              (bank-sampled center)
        2. Sample tangent-space Gaussian noise ξ ~ N(0, σ² I_3)    in so(3)
        3. R_init = R_bank · exp(ξ_×)                             (right / local perturb)

    σ controls the local spread around each bank rotation:
        σ → 0   : collapses to the discrete empirical bank (= 'ramachandran' v1)
        σ = 0.5 rad (default) : ≈28.6° local cluster around each bank mode
        σ large : more diffuse around bank rotations; does NOT converge to
                  Uniform(SO(3)) in any clean way (axis-angle wraps near π).
                  For true uniform exploration, mix with 'uniform' externally.

    Caveat — *empirical*, not strictly Ramachandran:
        The bank is built from absolute PDB-frame residue rotations, not from
        (φ, ψ)-derived torsions. It reflects natural antibody-backbone frame
        statistics, which *contain* Ramachandran-mode information, but the
        bank is best described as an "empirical antibody-backbone SO(3) prior"
        rather than a true (φ, ψ)-conditional Ramachandran prior. An
        anchor-relative bank (left as future work) would be more rigorous.

The bank is loaded from data_priors/rotation_bank.pt.
If missing, the call falls back to Uniform(SO(3)) with a warning (set
`strict=True` to error instead — useful in paper experiments to avoid silent
mode degradation).

Build with: python tools_gw/build_priors.py --rotation
"""
import os
import warnings
import torch
from diffab.modules.common.so3 import (
    random_uniform_so3, rotation_to_so3vec, so3vec_to_rotation,
)

# Location of the prior data (empirical rotation bank, germline marginals).
# Defaults to src/abflowment/data_priors inside this repository.
_PRIOR_DIR = os.environ.get('ABFLOWMENT_PRIORS',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data_priors'))


_ROT_BANK = None                # CPU canonical (M, 3, 3) tensor
_ROT_BANK_DEV = {}              # device -> (M, 3, 3) on that device (cache)
_ROT_BANK_PATH = os.path.join(_PRIOR_DIR, 'rotation_bank.pt')

# Default tangent-space Gaussian std (radians) for 'ramachandran_so3'.
# 0.5 rad ≈ 28.6° — narrow enough to keep bank-mode structure, wide enough to
# give the FM net usable continuous support.
DEFAULT_RAMA_SO3_SIGMA = 0.5


def _validate_bank(R: torch.Tensor, tol: float = 1e-3) -> tuple:
    """Check bank tensor is a stack of valid rotations.

    Returns (n_total, n_invalid, max_err). Logs (does not raise) if any entry
    fails RᵀR ≈ I or det(R) ≈ +1. Used at load time to surface bank corruption
    early.
    """
    M = R.shape[0]
    # Orthonormality
    RtR = R.transpose(-1, -2) @ R                       # (M, 3, 3)
    eye = torch.eye(3).expand_as(RtR)
    ortho_err = (RtR - eye).abs().reshape(M, -1).max(dim=1).values   # (M,)
    # Right-handedness
    det = torch.linalg.det(R)                            # (M,)
    bad_ortho = ortho_err > tol
    bad_det = (det - 1.0).abs() > tol
    bad = bad_ortho | bad_det
    return M, int(bad.sum()), float(ortho_err.max())


def _load_rotation_bank(path: str = _ROT_BANK_PATH) -> torch.Tensor:
    global _ROT_BANK
    if _ROT_BANK is not None:
        return _ROT_BANK
    if not os.path.exists(path):
        return None
    R = torch.load(path, map_location='cpu')   # (M, 3, 3)
    # One-time validation; warn if entries look non-rotational.
    M, n_invalid, max_err = _validate_bank(R)
    if n_invalid > 0:
        warnings.warn(
            f"rotation_bank validation: {n_invalid}/{M} entries fail orthonormality "
            f"or det check (max ortho err = {max_err:.2e}). Consider rebuilding "
            f"bank with SVD projection in build_rotation_bank_from_pdb_dir.",
            RuntimeWarning,
        )
    _ROT_BANK = R
    return _ROT_BANK


def sample_rotation_prior(
    shape: tuple,
    device: torch.device,
    mode: str = 'uniform',
    sigma: float = DEFAULT_RAMA_SO3_SIGMA,
    strict: bool = False,
) -> torch.Tensor:
    """Sample initial rotation R_init.

    Args:
        shape  : (N, L) — number of (sample, residue) pairs to fill
        device : torch device
        mode   : 'uniform' | 'ramachandran' | 'ramachandran_so3'
        sigma  : tangent-space std for 'ramachandran_so3' mode (radians)
        strict : if True and the bank is missing for a non-'uniform' mode,
                 raise FileNotFoundError instead of silently degrading to
                 Uniform(SO(3)). Recommended for paper experiments.

    Returns:
        R_init : (N, L, 3) — so3vec representation (axis-angle, FullFM's format)
    """
    if mode == 'uniform':
        return random_uniform_so3(list(shape), device=device)

    if mode in ('ramachandran', 'ramachandran_so3'):
        bank = _load_rotation_bank()
        if bank is None:
            msg = (
                f"rotation_bank.pt not found at {_ROT_BANK_PATH}; "
                f"requested mode={mode!r}."
            )
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg + " Falling back to Uniform(SO(3)).", RuntimeWarning)
            return random_uniform_so3(list(shape), device=device)

        N, L = shape
        M = bank.shape[0]
        # Device cache: avoid re-uploading the bank on every batch
        dev_key = str(device)
        if dev_key not in _ROT_BANK_DEV:
            _ROT_BANK_DEV[dev_key] = bank.to(device)
        bank_dev = _ROT_BANK_DEV[dev_key]
        idx = torch.randint(0, M, (N * L,), device=device)
        R_bank = bank_dev[idx].view(N, L, 3, 3)

        if mode == 'ramachandran':
            return rotation_to_so3vec(R_bank)

        # ramachandran_so3 — right/local perturbation: R_init = R_bank · exp(ξ_×)
        # ξ ~ N(0, σ² I_3) in so(3); we keep the FM net's so3vec format and
        # represent the noise as so3vec, convert to rotation matrix, compose,
        # convert back.
        assert float(sigma) >= 0.0, f"sigma must be >= 0, got {sigma}"
        noise_so3vec = torch.randn(N, L, 3, device=device) * sigma   # so(3)
        R_noise = so3vec_to_rotation(noise_so3vec)                   # (N, L, 3, 3)
        R_init = R_bank @ R_noise                                    # right/local perturb
        return rotation_to_so3vec(R_init)                            # (N, L, 3)

    raise ValueError(f"unknown rotation prior mode: {mode}")


# ===================================================================
# Bank builder helper (run once via tools_gw/build_priors.py)
# ===================================================================

def build_rotation_bank_from_pdb_dir(pdb_dir: str, out_path: str, max_samples: int = 50000):
    """Extract local frame rotations R_i from natural protein backbones.

    For each residue with valid (N, Cα, C) atoms, build the local frame:
        e1 = (C - Cα) / |C - Cα|
        e3 = (e1 × (Cα - N)) / |...|
        e2 = e3 × e1
        R  = [e1 | e2 | e3]   shape (3, 3)

    Save the collected rotations as (M, 3, 3) tensor.
    """
    import glob, numpy as np
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    rotations = []
    files = sorted(glob.glob(os.path.join(pdb_dir, '*.pdb')))
    print(f"[build_rotation_bank] scanning {len(files)} PDBs ...")

    for k, fpath in enumerate(files):
        if len(rotations) >= max_samples:
            break
        try:
            s = parser.get_structure('s', fpath)[0]
        except Exception:
            continue
        for ch in s:
            for r in ch:
                if any(a not in r for a in ('N', 'CA', 'C')):
                    continue
                N  = r['N'].get_vector().get_array()
                CA = r['CA'].get_vector().get_array()
                C  = r['C'].get_vector().get_array()
                v1 = C - CA
                v2 = N - CA
                n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
                if n1 < 1e-3 or n2 < 1e-3:
                    continue
                e1 = v1 / n1
                e3 = np.cross(e1, v2 / n2)
                en3 = np.linalg.norm(e3)
                if en3 < 1e-3:
                    continue
                e3 /= en3
                e2 = np.cross(e3, e1)
                R = np.stack([e1, e2, e3], axis=1)  # (3, 3)
                rotations.append(R)
                if len(rotations) >= max_samples:
                    break
        if (k + 1) % 200 == 0:
            print(f"  scanned {k+1}/{len(files)} PDBs, {len(rotations)} rotations so far")

    R_bank = torch.tensor(np.stack(rotations), dtype=torch.float32)   # (M, 3, 3)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(R_bank, out_path)
    print(f"[build_rotation_bank] saved {R_bank.shape} to {out_path}")
    return R_bank
