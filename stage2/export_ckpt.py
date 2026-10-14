#!/usr/bin/env python
"""Inject the base model definition into an alignment checkpoint so the sampler
can load it directly."""
import os as _os

# Paths can be overridden with environment variables. The defaults are the ones
# used by the environment that produced these results.
#   ABFLOWMENT_CODE     model and training code root
#   ABFLOWMENT_DATA     processed SAbDab data and benchmark files
#   ABFLOWMENT_SAMPLES  sampling and scoring outputs
#   ABFLOWMENT_WORK     analysis scripts and split definitions
ABFLOWMENT_CODE = _os.environ.get('ABFLOWMENT_CODE', '/home/jovyan/AbFlowment/nca_fmAb_prior/diffab_cohesive_embed')
import torch, sys, os, copy

BASE = ABFLOWMENT_CODE + '/logs_prior_ablation_v3/prior_rot_pos_2026_06_22__11_06_05_prior_rot_pos/checkpoints/100000.pt'

def main(src, dst):
    base = torch.load(BASE, map_location='cpu')
    ck = torch.load(src, map_location='cpu')
    cfg = copy.deepcopy(ck['config'])
    cfg['model'] = copy.deepcopy(base['config']['model'])   # inject the type/dims/prior definitions
    out = {'config': cfg, 'model': ck['model'], 'iteration': ck.get('iteration')}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(out, dst)
    print(f'{os.path.basename(src)} -> {dst}  (iter={out["iteration"]})')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
