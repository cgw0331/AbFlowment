#!/usr/bin/env python3
import os
import shutil
import argparse

import torch
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from diffab.datasets import get_dataset
from diffab.models import get_model
from diffab.utils.misc import *
from diffab.utils.train import *
from diffab.utils.nca import (
    NCAContextCollate,
    compute_aux_penalty,
    safe_zscore,
    finite_fill,
)


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def build_model_from_checkpoint(ckpt_path, device, prior_overrides=None):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = get_model(ckpt['config'].model).to(device)
    lsd = model.load_state_dict(ckpt['model'], strict=True)
    # === Apply prior overrides (for prior ablation experiments) ===
    if prior_overrides is not None:
        for k, v in prior_overrides.items():
            if hasattr(model.flow_matching, k):
                setattr(model.flow_matching, k, v)
                print(f"  [prior override] model.flow_matching.{k} = {v}")
    return model, ckpt, lsd


def freeze_model(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def compute_reward_integrated_teacher(batch, cfg):
    # finite_fill: NaN->0 so disabled-coefficient terms (0*NaN) don't poison reward
    contact = finite_fill(batch['nca_metric_contact_recovery'])
    mean_min_ag = finite_fill(batch['nca_metric_mean_min_ag'])
    ref_mean_min_ag = finite_fill(batch['nca_metric_ref_mean_min_ag'])
    clash = finite_fill(batch['nca_metric_interface_clash_score'])
    ddaff = finite_fill(batch['nca_metric_ddaffinity_ddg_mean'])

    # Main terms
    delta_far = float(cfg.teacher.main.get('delta_far', 0.5))
    far_pen = torch.relu(mean_min_ag - (ref_mean_min_ag + delta_far))

    # === reward_mode switch (added for v3/v4 ablation) ===
    # 'zscore' (default v1/v2) : rank-only via per-ctx z-score → mean-shift & scale invariant
    # 'raw'                    : -ddG / beta_dG_scale (magnitude-aware listwise) — Option A
    # 'advantage'              : -(ddG - ctx_mean) / beta_dG_scale (advantage vs ctx mean) — Option B
    reward_mode = str(cfg.teacher.main.get('reward_mode', 'zscore')).lower()
    beta_dG_scale = float(cfg.teacher.main.get('beta_dG_scale', 10.0))
    if reward_mode == 'raw':
        ddaff_reward = -ddaff / beta_dG_scale
    elif reward_mode == 'advantage':
        ctx_mean = ddaff.mean(dim=-1, keepdim=True)
        ddaff_reward = -(ddaff - ctx_mean) / beta_dG_scale
    else:
        ddaff_reward = -safe_zscore(ddaff, dim=-1)
    far_term = safe_zscore(far_pen, dim=-1)
    clash_term = safe_zscore(clash, dim=-1)

    # Constraint terms previously separated as auxiliary loss
    aux_terms = compute_aux_penalty(batch, cfg.teacher.constraints)
    pppl_term = safe_zscore(aux_terms['plaus_pen'], dim=-1)
    dev_term = safe_zscore(aux_terms['dev_pen'], dim=-1)

    reward = (
        float(cfg.teacher.main.get('ddaffinity_ddg', 1.0)) * ddaff_reward
        - float(cfg.teacher.main.get('far_penalty', 0.5)) * far_term
        - float(cfg.teacher.main.get('interface_clash', 2.0)) * clash_term
        - float(cfg.teacher.constraints.get('pppl_penalty', 0.3)) * pppl_term
        - float(cfg.teacher.constraints.get('dev_penalty', 0.3)) * dev_term
    )
    teacher_logits = reward / float(cfg.teacher.beta_ctx)
    teacher_probs = torch.softmax(teacher_logits, dim=-1)

    return {
        'reward': reward,
        'teacher_logits': teacher_logits,
        'teacher_probs': teacher_probs,
        'ddaff_reward': ddaff_reward,
        'far_pen': far_pen,
        'clash_term': clash_term,
        'pppl_pen': aux_terms['plaus_pen'],
        'dev_pen': aux_terms['dev_pen'],
    }


def compute_batch_losses(model, reference_model, batch, config, device):
    del device
    group_sizes = batch['nca_group_sizes']
    if int(group_sizes.min().item()) != int(group_sizes.max().item()):
        raise ValueError('Variable group sizes are not supported in this RR-NCA v1 implementation.')
    K = int(group_sizes[0].item())
    B = int(batch['nca_num_groups'].item())

    # Use the same corruption state for policy and frozen reference.
    n_samples = batch['generate_flag'].shape[0]
    t_min = float(getattr(model.flow_matching, 't_min', 1e-3))
    t_max = float(getattr(model.flow_matching, 't_max', 1.0))
    shared_t = torch.rand(n_samples, device=batch['generate_flag'].device) * (t_max - t_min) + t_min

    prepared_state = model.prepare_score_state(batch, t=shared_t)
    score_dict = model.score_candidates_from_state(
        batch,
        prepared_state=prepared_state,
        score_opt=config.nca.student_score,
    )
    student_scores = score_dict['score'].view(B, K)

    with torch.no_grad():
        ref_score_dict = reference_model.score_candidates_from_state(
            batch,
            prepared_state=prepared_state,
            score_opt=config.nca.student_score,
        )
        reference_scores = ref_score_dict['score'].view(B, K)

    teacher_ctx = compute_reward_integrated_teacher(batch, config.nca)

    relative_coef = float(config.nca.reference.get('relative_coef', 1.0))
    relative_scores = student_scores - relative_coef * reference_scores

    log_p_ctx = torch.log_softmax(
        relative_scores / float(config.nca.student_temperature), dim=-1
    )
    loss_nca_ctx = -(
        teacher_ctx['teacher_probs'] * log_p_ctx
    ).sum(dim=-1).mean()

    # High-reward reconstruction loss: emphasize candidates favored by teacher.
    reward_weights = teacher_ctx['teacher_probs'].detach()
    candidate_loss = score_dict['candidate_loss'].view(B, K)
    loss_hr_rec = (reward_weights * candidate_loss).sum(dim=-1).mean()

    # === v3 new loss components (per-ctx isolated) ===
    # ddG used for positive/negative classification (per-ctx)
    ddG_tensor = batch.get('nca_metric_ddG', None)
    if ddG_tensor is None:
        ddG_tensor = batch.get('nca_metric_ddaffinity_ddg_mean', None)
    if ddG_tensor is None:
        ddG_tensor = torch.zeros((B, K), device=student_scores.device)
    else:
        ddG_tensor = ddG_tensor.to(student_scores.device).view(B, K)

    positive_mask = (ddG_tensor < 0).float()        # (B, K)
    negative_mask = (ddG_tensor > 0).float()        # (B, K)

    # --- L_aff_pos : mass-weighted positive reconstruction ---
    raw_pos_w = positive_mask * teacher_ctx['teacher_probs'].detach()
    pos_w = raw_pos_w / (raw_pos_w.sum(dim=-1, keepdim=True) + 1e-8)
    loss_aff_pos = (pos_w * candidate_loss).sum(dim=-1).mean()

    # --- L_neg_triplet : ReLU(margin - (L_FM(neg) - L_FM(pos))), per-ctx pairs ---
    margin_t = float(config.nca.get('margin_triplet', 1.0))
    # (B, K, K): diff[b, k_n, k_p] = L_FM(k_n) - L_FM(k_p)
    diff = candidate_loss.unsqueeze(-1) - candidate_loss.unsqueeze(-2)
    pair_mask_neg = negative_mask.unsqueeze(-1) * positive_mask.unsqueeze(-2)   # neg outer, pos inner
    triplet = torch.relu(margin_t - diff) * pair_mask_neg
    n_pairs = pair_mask_neg.sum(dim=(-1, -2)).clamp(min=1.0)
    loss_neg_triplet = (triplet.sum(dim=(-1, -2)) / n_pairs).mean()

    # --- L_margin : explicit listwise gap (positive best vs negative worst) ---
    margin_lw = float(config.nca.get('margin_listwise', 1.0))
    big_neg = -1e6
    log_p_pos_only = log_p_ctx + (positive_mask - 1.0) * (-big_neg)   # -inf for non-pos
    log_p_neg_only = log_p_ctx + (negative_mask - 1.0) * (-big_neg)
    log_p_pos_best  = log_p_pos_only.max(dim=-1).values               # (B,)
    log_p_neg_worst = log_p_neg_only.max(dim=-1).values               # (B,) — best of negatives
    # If a ctx has no positive or no negative, mask its loss
    has_both = (positive_mask.sum(dim=-1) > 0) & (negative_mask.sum(dim=-1) > 0)
    margin_per_ctx = torch.relu(margin_lw - (log_p_pos_best - log_p_neg_worst))
    margin_per_ctx = margin_per_ctx * has_both.float()
    loss_margin = margin_per_ctx.sum() / has_both.float().sum().clamp(min=1.0)

    # --- L_dpo_pair : DPO pairwise (S4 ablation), uses RR ratio form ---
    beta_dpo = float(config.nca.get('beta_dpo', 1.0))
    # r = -(s_theta - s_ref) = log p_theta - log p_ref
    r_dpo = -(student_scores - reference_scores)
    # (B, K, K): r_diff[b, k_p, k_n] = r[k_p] - r[k_n]
    r_diff = r_dpo.unsqueeze(-1) - r_dpo.unsqueeze(-2)
    pair_mask_dpo = positive_mask.unsqueeze(-1) * negative_mask.unsqueeze(-2)   # pos outer, neg inner
    dpo_per_pair = -torch.nn.functional.logsigmoid(beta_dpo * r_diff) * pair_mask_dpo
    n_pairs_dpo = pair_mask_dpo.sum(dim=(-1, -2)).clamp(min=1.0)
    loss_dpo_pair = (dpo_per_pair.sum(dim=(-1, -2)) / n_pairs_dpo).mean()

    with torch.no_grad():
        teacher_entropy = -(
            teacher_ctx['teacher_probs'] * torch.log(teacher_ctx['teacher_probs'] + 1e-8)
        ).sum(dim=-1).mean()

    loss_dict = {
        'rr_nca': loss_nca_ctx,
        'hr_rec': loss_hr_rec,
        'aff_pos': loss_aff_pos,
        'neg_triplet': loss_neg_triplet,
        'margin': loss_margin,
        'dpo_pair': loss_dpo_pair,
        'score_rot': score_dict['rot'].mean(),
        'score_pos': score_dict['pos'].mean(),
        'score_seq': score_dict['seq'].mean(),
        'student_score_mean': score_dict['score'].mean(),
        'reference_score_mean': ref_score_dict['score'].mean(),
        'relative_score_mean': (score_dict['score'] - relative_coef * ref_score_dict['score']).mean(),
        'teacher_entropy': teacher_entropy,
        'reward_mean': teacher_ctx['reward'].mean(),
        'ddaff_reward_mean': teacher_ctx['ddaff_reward'].mean(),
        'far_pen_mean': teacher_ctx['far_pen'].mean(),
        'clash_term_mean': teacher_ctx['clash_term'].mean(),
        'pppl_pen_mean': teacher_ctx['pppl_pen'].mean(),
        'dev_pen_mean': teacher_ctx['dev_pen'].mean(),
    }
    return loss_dict


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--logdir', type=str, default='./logs_rr_nca')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--finetune', type=str, default=None)
    parser.add_argument('--reference', type=str, default=None)
    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--max-iters', type=int, default=None)
    args = parser.parse_args()

    config, config_name = load_config(args.config)
    if args.max_iters is not None:
        config.train.max_iters = args.max_iters
    seed_all(config.train.seed)

    if args.debug:
        logger = get_logger('train_rr_nca', None)
        writer = BlackHole()
    else:
        if args.resume:
            log_dir = os.path.dirname(os.path.dirname(args.resume))
        else:
            log_dir = get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
        ckpt_dir = os.path.join(log_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        logger = get_logger('train_rr_nca', log_dir)
        writer = torch.utils.tensorboard.SummaryWriter(log_dir)
        if not os.path.exists(os.path.join(log_dir, os.path.basename(args.config))):
            shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
    logger.info(args)
    logger.info(config)

    logger.info('Loading RR-NCA datasets...')
    train_dataset = get_dataset(config.dataset.train)
    val_dataset = get_dataset(config.dataset.val)
    collate_fn = NCAContextCollate(eight=True)

    train_iterator = inf_iterator(DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    ))
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    logger.info('RR-NCA Train contexts %d | Val contexts %d' % (len(train_dataset), len(val_dataset)))

    base_ckpt_path = args.finetune if args.finetune is not None else config.model.checkpoint
    ref_ckpt_path = args.reference if args.reference is not None else config.nca.reference.checkpoint

    # Optional prior ablation overrides from config (apply to policy AND reference)
    prior_cfg = config.get('prior', None)
    prior_overrides = dict(prior_cfg) if prior_cfg is not None else None

    logger.info('Loading policy checkpoint: %s' % base_ckpt_path)
    model, base_ckpt, lsd = build_model_from_checkpoint(base_ckpt_path, args.device,
                                                       prior_overrides=prior_overrides)
    logger.info(str(lsd))
    logger.info('Number of policy parameters: %d' % count_parameters(model))

    logger.info('Loading frozen reference checkpoint: %s' % ref_ckpt_path)
    reference_model, _, ref_lsd = build_model_from_checkpoint(ref_ckpt_path, args.device,
                                                              prior_overrides=prior_overrides)
    freeze_model(reference_model)
    logger.info(str(ref_lsd))
    logger.info('Frozen reference ready.')

    optimizer = get_optimizer(config.train.optimizer, model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)
    optimizer.zero_grad()
    it_first = 1

    if args.resume is not None:
        logger.info('Resuming RR-NCA checkpoint: %s' % args.resume)
        ckpt = torch.load(args.resume, map_location=args.device)
        it_first = ckpt['iteration']
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])

    def train(it):
        time_start = current_milli_time()
        model.train()
        reference_model.eval()
        batch = recursive_to(next(train_iterator), args.device)
        loss_dict = compute_batch_losses(model, reference_model, batch, config, args.device)
        loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
        loss_dict['overall'] = loss
        time_forward_end = current_milli_time()

        loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        time_backward_end = current_milli_time()

        log_losses(loss_dict, it, 'train', logger, writer, others={
            'grad': orig_grad_norm,
            'lr': optimizer.param_groups[0]['lr'],
            'time_forward': (time_forward_end - time_start) / 1000,
            'time_backward': (time_backward_end - time_forward_end) / 1000,
        })

        if not torch.isfinite(loss):
            raise RuntimeError('NaN or Inf detected in RR-NCA training loss.')

    def validate(it):
        loss_tape = ValidationLossTape()
        with torch.no_grad():
            model.eval()
            reference_model.eval()
            for batch in tqdm(val_loader, desc='Validate RR-NCA', dynamic_ncols=True):
                batch = recursive_to(batch, args.device)
                loss_dict = compute_batch_losses(model, reference_model, batch, config, args.device)
                loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
                loss_dict['overall'] = loss
                loss_tape.update(loss_dict, 1)

        avg_loss = loss_tape.log(it, logger, writer, 'val')
        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        else:
            scheduler.step()
        return avg_loss

    try:
        for it in range(it_first, config.train.max_iters + 1):
            train(it)
            if it % config.train.val_freq == 0:
                avg_val_loss = validate(it)
                if not args.debug:
                    ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                    torch.save({
                        'config': config,
                        'base_checkpoint': base_ckpt_path,
                        'reference_checkpoint': ref_ckpt_path,
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'iteration': it,
                        'avg_val_loss': avg_val_loss,
                    }, ckpt_path)
    except KeyboardInterrupt:
        logger.info('Terminating...')
