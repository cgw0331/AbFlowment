"""Model registry.

`abflowment` is the current name. Checkpoints trained before the rename carry
`model.type: fmab` in their stored config, so that key is kept as an alias and
resolves to the same class.
"""
import warnings

_MODEL_DICT = {}

# legacy name -> current name
_ALIASES = {'fmab': 'abflowment'}


def register_model(name):
    def decorator(cls):
        _MODEL_DICT[name] = cls
        return cls
    return decorator


def get_model(cfg):
    name = cfg.type
    if name not in _MODEL_DICT and name in _ALIASES:
        warnings.warn(
            f"model type {name!r} is the pre-rename name; using {_ALIASES[name]!r}. "
            "Checkpoints keep working, but new configs should say "
            f"{_ALIASES[name]!r}.", DeprecationWarning, stacklevel=2)
        name = _ALIASES[name]
    return _MODEL_DICT[name](cfg)
