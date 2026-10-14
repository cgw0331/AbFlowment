"""
Flow Matching Antibody Design model with CohesivenessEmbedding + LiabilityMapBuilder.

Mirrors DiffusionAntibodyDesign (diffab.py) but replaces FullDPM with FullFM.
Supports:
  - CohesivenessEmbedding (additive residue feature enrichment)
  - Liability-aware loss decomposition (anchor/global/dev)
  - score_candidates() for NCA compatibility
  - sample() with Euler/RK4 ODE integration
"""

import torch
import torch.nn as nn

from diffab.modules.common.geometry import construct_3d_basis
from diffab.modules.common.so3 import rotation_to_so3vec
from diffab.modules.encoders.residue import ResidueEmbedding
from diffab.modules.encoders.pair import PairEmbedding
from diffab.modules.diffusion.fm_full import FullFM
from diffab.modules.liability_map import LiabilityMapBuilder
from diffab.utils.protein.constants import max_num_heavyatoms, BBHeavyAtom
from ._base import register_model


resolution_to_num_atoms = {
    'backbone+CB': 5,
    'full': max_num_heavyatoms
}


@register_model('abflowment')
class AbFlowment(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        num_atoms = resolution_to_num_atoms[cfg.get('resolution', 'full')]

        use_cohesiveness = cfg.get('use_cohesiveness', True)
        window_size = cfg.get('window_size', 15)
        cohesiveness_overlapping = cfg.get('cohesiveness_overlapping', 2)
        cohesiveness_min_window_size = cfg.get('cohesiveness_min_window_size', 7)
        cohesiveness_debug = cfg.get('cohesiveness_debug', False)
        cohesiveness_debug_max_samples = cfg.get('cohesiveness_debug_max_samples', 5)
        cohesiveness_mask_augment_prob = cfg.get('cohesiveness_mask_augment_prob', 0.1)
        cohesiveness_mask_augment_count = cfg.get('cohesiveness_mask_augment_count', (1, 2))
        cohesiveness_packing_radius = cfg.get('cohesiveness_packing_radius', 8.0)
        cohesiveness_mask_augment_min_residues = cfg.get('cohesiveness_mask_augment_min_residues', 5)

        self.residue_embed = ResidueEmbedding(
            cfg.res_feat_dim,
            num_atoms,
            use_cohesiveness=use_cohesiveness,
            window_size=window_size,
            cohesiveness_overlapping=cohesiveness_overlapping,
            cohesiveness_min_window_size=cohesiveness_min_window_size,
            cohesiveness_debug=cohesiveness_debug,
            cohesiveness_debug_max_samples=cohesiveness_debug_max_samples,
            cohesiveness_mask_augment_prob=cohesiveness_mask_augment_prob,
            cohesiveness_mask_augment_count=cohesiveness_mask_augment_count,
            cohesiveness_packing_radius=cohesiveness_packing_radius,
            cohesiveness_mask_augment_min_residues=cohesiveness_mask_augment_min_residues,
        )
        self.pair_embed = PairEmbedding(cfg.pair_feat_dim, num_atoms,
                                        use_multiscale=cfg.get('use_multiscale', True))

        self.flow_matching = FullFM(
            cfg.res_feat_dim,
            cfg.pair_feat_dim,
            **cfg.get('flow_matching', {}),
        )

        self.use_liability = cfg.get('use_liability', False)
        if self.use_liability:
            liab_cfg = dict(cfg.get('liability', {}))
            self.liability_loss_mode = liab_cfg.pop('loss_mode', 'anchor_edit_dev')
            self.anchor_rot_coef = liab_cfg.pop('anchor_rot_coef', 1.0)
            self.anchor_pos_coef = liab_cfg.pop('anchor_pos_coef', 1.0)
            self.anchor_seq_coef = liab_cfg.pop('anchor_seq_coef', 1.0)
            self.global_rot_coef = liab_cfg.pop('global_rot_coef', 1.0)
            self.global_pos_coef = liab_cfg.pop('global_pos_coef', 1.0)
            self.global_seq_coef = liab_cfg.pop('global_seq_coef', 1.0)
            self.global_loss_scale_start = liab_cfg.pop('global_loss_scale_start', 1.0)
            self.global_loss_scale_end = liab_cfg.pop('global_loss_scale_end', 1.0)
            self.global_loss_decay_start_step = liab_cfg.pop('global_loss_decay_start_step', 0)
            self.global_loss_decay_end_step = liab_cfg.pop('global_loss_decay_end_step', 0)

            self.liability_map = LiabilityMapBuilder(**liab_cfg)

    def encode(self, batch, remove_structure, remove_sequence):
        context_mask = torch.logical_and(
            batch['mask_heavyatom'][:, :, BBHeavyAtom.CA],
            ~batch['generate_flag']
        )

        structure_mask = context_mask if remove_structure else None
        sequence_mask = context_mask if remove_sequence else None

        res_feat = self.residue_embed(
            aa=batch['aa'],
            res_nb=batch['res_nb'],
            chain_nb=batch['chain_nb'],
            pos_atoms=batch['pos_heavyatom'],
            mask_atoms=batch['mask_heavyatom'],
            fragment_type=batch['fragment_type'],
            structure_mask=structure_mask,
            sequence_mask=sequence_mask,
        )

        pair_feat = self.pair_embed(
            aa=batch['aa'],
            res_nb=batch['res_nb'],
            chain_nb=batch['chain_nb'],
            pos_atoms=batch['pos_heavyatom'],
            mask_atoms=batch['mask_heavyatom'],
            structure_mask=structure_mask,
            sequence_mask=sequence_mask,
        )

        R = construct_3d_basis(
            batch['pos_heavyatom'][:, :, BBHeavyAtom.CA],
            batch['pos_heavyatom'][:, :, BBHeavyAtom.C],
            batch['pos_heavyatom'][:, :, BBHeavyAtom.N],
        )
        p = batch['pos_heavyatom'][:, :, BBHeavyAtom.CA]

        return res_feat, pair_feat, R, p

    def forward(self, batch):
        mask_generate = batch['generate_flag']
        mask_res = batch['mask']
        res_feat, pair_feat, R_0, p_0 = self.encode(
            batch,
            remove_structure=self.cfg.get('train_structure', True),
            remove_sequence=self.cfg.get('train_sequence', True),
        )
        v_0 = rotation_to_so3vec(R_0)
        s_0 = batch['aa']

        fm_kwargs = {
            'v_0': v_0,
            'p_0': p_0,
            's_0': s_0,
            'res_feat': res_feat,
            'pair_feat': pair_feat,
            'mask_generate': mask_generate,
            'mask_res': mask_res,
            'denoise_structure': self.cfg.get('train_structure', True),
            'denoise_sequence': self.cfg.get('train_sequence', True),
            'chain_nb': batch['chain_nb'],
            'res_nb': batch['res_nb'],
            # the anchor_ag position prior uses this to identify the antigen (Fragment.Antigen == 3)
            'fragment_type': batch['fragment_type'],
        }

        if self.use_liability:
            m_soft, w_bind, w_dev, w_pack = self.liability_map(batch, mask_generate)
            a_fixed, d_edit = self.liability_map.compute_loss_weights(
                m_soft, w_bind, w_dev, w_pack
            )
            fm_kwargs['m_soft'] = m_soft
            fm_kwargs['w_bind'] = w_bind
            fm_kwargs['w_dev'] = w_dev
            fm_kwargs['w_pack'] = w_pack
            fm_kwargs['a_fixed'] = a_fixed
            fm_kwargs['d_edit'] = d_edit
            fm_kwargs['liability_builder'] = self.liability_map
            fm_kwargs['step'] = int(batch.get('step', 0))
            fm_kwargs['liability_loss_mode'] = self.liability_loss_mode
            fm_kwargs['anchor_rot_coef'] = self.anchor_rot_coef
            fm_kwargs['anchor_pos_coef'] = self.anchor_pos_coef
            fm_kwargs['anchor_seq_coef'] = self.anchor_seq_coef
            fm_kwargs['global_rot_coef'] = self.global_rot_coef
            fm_kwargs['global_pos_coef'] = self.global_pos_coef
            fm_kwargs['global_seq_coef'] = self.global_seq_coef
            fm_kwargs['global_loss_scale_start'] = self.global_loss_scale_start
            fm_kwargs['global_loss_scale_end'] = self.global_loss_scale_end
            fm_kwargs['global_loss_decay_start_step'] = self.global_loss_decay_start_step
            fm_kwargs['global_loss_decay_end_step'] = self.global_loss_decay_end_step

        loss_dict = self.flow_matching(**fm_kwargs)
        return loss_dict

    def score_candidates(self, batch, t=None, score_opt=None):
        if score_opt is None:
            score_opt = {}

        mask_generate = batch['generate_flag']
        mask_res = batch['mask']
        res_feat, pair_feat, R_0, p_0 = self.encode(
            batch,
            remove_structure=self.cfg.get('train_structure', True),
            remove_sequence=self.cfg.get('train_sequence', True),
        )
        v_0 = rotation_to_so3vec(R_0)
        s_0 = batch['aa']

        return self.flow_matching.score_candidates(
            v_0=v_0,
            p_0=p_0,
            s_0=s_0,
            res_feat=res_feat,
            pair_feat=pair_feat,
            mask_generate=mask_generate,
            mask_res=mask_res,
            denoise_structure=self.cfg.get('train_structure', True),
            denoise_sequence=self.cfg.get('train_sequence', True),
            t=t,
            rot_coef=score_opt.get('rot_coef', 1.0),
            pos_coef=score_opt.get('pos_coef', 1.0),
            seq_coef=score_opt.get('seq_coef', 1.0),
        )

    def prepare_score_state(self, batch, t=None):
        mask_generate = batch['generate_flag']
        res_feat, pair_feat, R_0, p_0 = self.encode(
            batch,
            remove_structure=self.cfg.get('train_structure', True),
            remove_sequence=self.cfg.get('train_sequence', True),
        )
        v_0 = rotation_to_so3vec(R_0)
        s_0 = batch['aa']

        score_state = self.flow_matching.prepare_score_state(
            v_0=v_0,
            p_0=p_0,
            s_0=s_0,
            mask_generate=mask_generate,
            denoise_structure=self.cfg.get('train_structure', True),
            denoise_sequence=self.cfg.get('train_sequence', True),
            t=t,
        )
        return {
            'res_feat': res_feat,
            'pair_feat': pair_feat,
            'score_state': score_state,
        }

    def score_candidates_from_state(self, batch, prepared_state, score_opt=None):
        if score_opt is None:
            score_opt = {}

        return self.flow_matching.score_candidates_from_state(
            score_state=prepared_state['score_state'],
            res_feat=prepared_state['res_feat'],
            pair_feat=prepared_state['pair_feat'],
            mask_generate=batch['generate_flag'],
            mask_res=batch['mask'],
            denoise_structure=self.cfg.get('train_structure', True),
            denoise_sequence=self.cfg.get('train_sequence', True),
            rot_coef=score_opt.get('rot_coef', 1.0),
            pos_coef=score_opt.get('pos_coef', 1.0),
            seq_coef=score_opt.get('seq_coef', 1.0),
        )

    @torch.no_grad()
    def sample(
        self,
        batch,
        sample_opt={
            'sample_structure': True,
            'sample_sequence': True,
            'num_steps': 200,
            'solver': 'rk4',
        }
    ):
        mask_generate = batch['generate_flag']
        mask_res = batch['mask']
        res_feat, pair_feat, R_0, p_0 = self.encode(
            batch,
            remove_structure=sample_opt.get('sample_structure', True),
            remove_sequence=sample_opt.get('sample_sequence', True),
        )
        v_0 = rotation_to_so3vec(R_0)
        s_0 = batch['aa']

        traj = self.flow_matching.sample(
            v_0, p_0, s_0,
            res_feat, pair_feat,
            mask_generate, mask_res,
            sample_structure=sample_opt.get('sample_structure', True),
            sample_sequence=sample_opt.get('sample_sequence', True),
            num_steps=sample_opt.get('num_steps', 200),
            solver=sample_opt.get('solver', 'rk4'),
            pbar=sample_opt.get('pbar', False),
        )
        return traj
