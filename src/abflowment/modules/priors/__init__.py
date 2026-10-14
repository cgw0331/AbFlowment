"""Modular source-distribution priors for joint Flow Matching.

Each module exposes a single function `sample_X_prior(...)` that returns
the FM source state for one modality, conditioned on the antibody-antigen
context. Selected at runtime via config flag.

Modules:
    position : anchor-centered Gaussian (vs current complex-centroid)
    rotation : Ramachandran/empirical-conditioned SO(3)
    sequence : germline-marginal categorical (vs current absorbing-MASK)
"""

from . import position
from . import rotation
from . import sequence

__all__ = ['position', 'rotation', 'sequence']
