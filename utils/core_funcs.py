import copy
import json
import math
import time
from argparse import Namespace
from collections import OrderedDict
import os
import pickle
import warnings

from lifelines.utils import concordance_index
import numpy as np
from sksurv.metrics import concordance_index_censored
import torch
from datasets_custom.dataset_generic import save_splits
from utils.utils import *
from utils.utils_loss import *
from torch.cuda.amp import GradScaler, autocast
import gc
import tqdm
from tqdm import trange
from torch.nn.utils.rnn import pad_sequence
import cv2
from utils.utils_metrics import *
from utils.utils_earlystop import *
import torch.nn.functional as F
from utils.crsd_losses import (
    censorship_to_event_indicator,
    pairwise_risk_distillation_loss,
    representation_distillation_loss,
    crsd_warmup_factor,
)
from utils.ema_teacher import update_model_and_projector

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stable_case_seed(case_id, seed):
    text = str(case_id)
    value = int(seed)
    for ch in text:
        value = (value * 131 + ord(ch)) % 2147483647
    return value


def apply_patch_order(x, coords, args):
    mode = getattr(args, 'patch_order_mode', 'stored')
    if mode in (None, '', 'stored'):
        return x, coords
    if mode not in ('random_shuffle', 'coord_sort'):
        raise ValueError(f'Unsupported patch_order_mode: {mode}')

    base_seed = int(getattr(args, 'seed', 7))
    batch_size = x.shape[0]
    ordered_x, ordered_coords = [], []
    for bag_idx in range(batch_size):
        valid = (coords[bag_idx] >= 0).all(dim=-1)
        n_valid = int(valid.sum().item())
        if n_valid <= 1:
            ordered_x.append(x[bag_idx])
            ordered_coords.append(coords[bag_idx])
            continue

        if mode == 'random_shuffle':
            case_ids = getattr(args, '_current_case_ids', None)
            case_id = case_ids[bag_idx] if case_ids is not None and bag_idx < len(case_ids) else bag_idx
            gen = torch.Generator()
            gen.manual_seed(_stable_case_seed(case_id, base_seed))
            order = torch.randperm(n_valid, generator=gen, device='cpu').to(x.device)
        else:
            cur_coords = coords[bag_idx, :n_valid].long()
            # Top-to-bottom then left-to-right coordinate scan.
            max_x = cur_coords[:, 0].max().clamp_min(0) + 1
            order = torch.argsort(cur_coords[:, 1] * max_x + cur_coords[:, 0], stable=True)

        full_order = torch.cat([order, torch.arange(n_valid, x.shape[1], device=x.device)])
        ordered_x.append(x[bag_idx].index_select(0, full_order))
        ordered_coords.append(coords[bag_idx].index_select(0, full_order))
    return torch.stack(ordered_x, dim=0), torch.stack(ordered_coords, dim=0)



def _unwrap_model(model):
    return model.module if hasattr(model, 'module') else model


def _prepare_patch_batch(datas, args, max_patch_num=20000):
    """Pad the complete host batch before virtual replica splitting."""
    x, coords, label, c, case_id = datas
    if bool(getattr(args, 'review3_global_eval', False)):
        from review3_inputs import select_view
        selected = [select_view(a, b, k, cap=max_patch_num, dataset=args.project_name) for a,b,k in zip(x,coords,case_id)]
        x, coords = [v[0] for v in selected], [v[1] for v in selected]
    if args.mode == 'patch':
        x = pad_sequence(x, batch_first=True, padding_value=0).cuda()
        coords = pad_sequence(coords, batch_first=True, padding_value=-1).cuda()
        args._current_case_ids = case_id
        x, coords = apply_patch_order(x, coords, args)
        if x.shape[1] > max_patch_num:
            x = x[:, :max_patch_num, :]
            coords = coords[:, :max_patch_num, :]
    if getattr(args, "patch_budget_protocol", None) == "prefix20000_v1":
        from fullbag_support import record_inputs
        record_inputs(args, case_id, (coords[:, :, 0] >= 0).sum(1).tolist(), padded_count=int(x.shape[1]))
    c = torch.as_tensor(c, device=x.device)
    label = torch.as_tensor(label, device=x.device)
    return x, coords, label, c, case_id


def _parse_model_output(model_out):
    graph_aux = None
    slide_embedding = None
    if isinstance(model_out, dict):
        pred = model_out['risk']
        slide_embedding = model_out.get('slide_embedding')
        aux = model_out.get('aux') or {}
        gate_scores = aux.get('gate_scores')
        loss_pamoe = aux.get('loss_pamoe')
        loss_router_reg = aux.get('loss_router_reg')
        graph_aux = aux.get('graph_aux')
    elif isinstance(model_out, (tuple, list)) and len(model_out) == 5:
        gate_scores, pred, loss_pamoe, loss_router_reg, graph_aux = model_out
    elif isinstance(model_out, (tuple, list)) and len(model_out) == 4:
        gate_scores, pred, loss_pamoe, loss_router_reg = model_out
    else:
        gate_scores, pred, loss_pamoe = model_out
        loss_router_reg = None
    return gate_scores, pred, loss_pamoe, loss_router_reg, graph_aux, slide_embedding


def parse_survival_output(model_out):
    """Compatibility parser returning risk, slide embedding and existing aux data."""
    gate_scores, risk, loss_pamoe, loss_router_reg, graph_aux, slide_embedding = _parse_model_output(model_out)
    return {
        'risk': risk,
        'slide_embedding': slide_embedding,
        'aux': {
            'gate_scores': gate_scores,
            'loss_pamoe': loss_pamoe,
            'loss_router_reg': loss_router_reg,
            'graph_aux': graph_aux,
        },
    }


def _balanced_chunk_slices(batch_size, num_chunks):
    actual_chunks = max(1, min(int(num_chunks), int(batch_size)))
    base, remainder = divmod(int(batch_size), actual_chunks)
    sizes = [base + (1 if idx < remainder else 0) for idx in range(actual_chunks)]
    slices, start = [], 0
    for size in sizes:
        slices.append(slice(start, start + size))
        start += size
    return slices


def _virtual_dp_rng_states(model, configured_chunks):
    raw_model = _unwrap_model(model)
    states = getattr(raw_model, '_virtual_dp_cuda_rng_states', None)
    if states is None or len(states) != int(configured_chunks):
        base_state = torch.cuda.get_rng_state().clone()
        states = [base_state.clone() for _ in range(int(configured_chunks))]
        raw_model._virtual_dp_cuda_rng_states = states
    return states


def _merge_graph_aux(graph_aux_list):
    graph_aux_list = [item for item in graph_aux_list if item is not None]
    if not graph_aux_list:
        return None
    merged_logs = {}
    log_keys = set().union(*((item.get('logs') or {}).keys() for item in graph_aux_list))
    for key in log_keys:
        values = [(item.get('logs') or {}).get(key) for item in graph_aux_list]
        values = [value for value in values if value is not None]
        if not values:
            continue
        if torch.is_tensor(values[0]):
            merged_logs[key] = torch.stack([value.reshape(()) for value in values]).mean()
        else:
            merged_logs[key] = sum(float(value) for value in values) / len(values)

    merged_diagnostics = {}
    diag_items = [item.get('diagnostics') for item in graph_aux_list if item.get('diagnostics') is not None]
    if diag_items:
        diag_keys = set().union(*(item.keys() for item in diag_items))
        for key in diag_keys:
            values = [item.get(key) for item in diag_items if item.get(key) is not None]
            if not values:
                continue
            if torch.is_tensor(values[0]):
                merged_diagnostics[key] = torch.cat(values, dim=0) if values[0].dim() > 0 else torch.stack(values)
            else:
                merged_diagnostics[key] = values
    return {'logs': merged_logs, 'diagnostics': merged_diagnostics or None}


def _set_graph_aux_on_args(args, graph_aux):
    if graph_aux is None:
        args._latest_expert_graph_logs = None
        args._latest_expert_graph_diagnostics = None
    else:
        args._latest_expert_graph_logs = graph_aux.get('logs', None)
        args._latest_expert_graph_diagnostics = graph_aux.get('diagnostics', None)


def _virtual_dp_forward(model, x, coords, args, use_fp16=True):
    raw_model = _unwrap_model(model)
    configured_chunks = int(getattr(args, 'virtual_dp_chunks', 1))
    slices = _balanced_chunk_slices(x.shape[0], configured_chunks)
    preserve_rng = bool(getattr(args, 'virtual_dp_preserve_rng', True))
    rng_states = _virtual_dp_rng_states(raw_model, configured_chunks) if preserve_rng else None

    preds, pamoe_losses, router_losses, graph_aux_list = [], [], [], []
    for replica_idx, shard in enumerate(slices):
        if rng_states is not None:
            torch.cuda.set_rng_state(rng_states[replica_idx])
        with torch.cuda.amp.autocast(enabled=use_fp16):
            model_out = raw_model(x[shard], coords=coords[shard])
            _, pred, loss_pamoe, loss_router_reg, graph_aux, _ = _parse_model_output(model_out)
        if rng_states is not None:
            rng_states[replica_idx] = torch.cuda.get_rng_state().clone()
        preds.append(pred)
        graph_aux_list.append(graph_aux)
        if loss_pamoe is not None:
            pamoe_losses.append(loss_pamoe.reshape(()))
        if loss_router_reg is not None:
            router_losses.append(loss_router_reg.reshape(()))

    if rng_states is not None:
        torch.cuda.set_rng_state(rng_states[0])
    pred = torch.cat(preds, dim=0)
    loss_pamoe = torch.stack(pamoe_losses) if pamoe_losses else None
    loss_router_reg = torch.stack(router_losses) if router_losses else None
    graph_aux = _merge_graph_aux(graph_aux_list)
    return pred, loss_pamoe, loss_router_reg, graph_aux


def _virtual_dp_replay_train_step(model, datas, args, loss_fn, optimizer,
                                  loss_scaler, max_patch_num=20000, use_fp16=True):
    x, coords, label, c, case_id = _prepare_patch_batch(datas, args, max_patch_num)
    raw_model = _unwrap_model(model)
    configured_chunks = int(getattr(args, 'virtual_dp_chunks', 1))
    slices = _balanced_chunk_slices(x.shape[0], configured_chunks)
    preserve_rng = bool(getattr(args, 'virtual_dp_preserve_rng', True))
    rng_states = _virtual_dp_rng_states(raw_model, configured_chunks) if preserve_rng else None

    start_states = []
    detached_preds, detached_pamoe, detached_router = [], [], []
    graph_aux_list = []
    for replica_idx, shard in enumerate(slices):
        if rng_states is not None:
            torch.cuda.set_rng_state(rng_states[replica_idx])
            start_states.append(rng_states[replica_idx].clone())
        else:
            start_states.append(None)
        with torch.cuda.amp.autocast(enabled=use_fp16):
            model_out = raw_model(x[shard], coords=coords[shard])
            _, pred, loss_pamoe, loss_router_reg, graph_aux, _ = _parse_model_output(model_out)
        if rng_states is not None:
            rng_states[replica_idx] = torch.cuda.get_rng_state().clone()
        detached_preds.append(pred.detach())
        graph_aux_list.append(graph_aux)
        if loss_pamoe is not None:
            detached_pamoe.append(loss_pamoe.detach().reshape(()))
        if loss_router_reg is not None:
            detached_router.append(loss_router_reg.detach().reshape(()))
        del model_out, pred, loss_pamoe, loss_router_reg, graph_aux

    _set_graph_aux_on_args(args, _merge_graph_aux(graph_aux_list))
    pred_proxy = torch.cat(detached_preds, dim=0).detach().requires_grad_(True)
    if torch.any(torch.isnan(pred_proxy)) or torch.any(torch.isinf(pred_proxy)):
        optimizer.zero_grad(set_to_none=True)
        bad_loss = pred_proxy.sum() * 0.0 + torch.tensor(float('nan'), device=pred_proxy.device)
        return bad_loss.detach(), pred_proxy.detach(), (x, coords, label, c, case_id)
    if args.task == 'survival':
        main_loss = loss_fn(S=pred_proxy, c=c, event_time=label)
    else:
        main_loss = loss_fn(pred_proxy, label)
    if torch.isnan(main_loss) or torch.isinf(main_loss):
        optimizer.zero_grad(set_to_none=True)
        return main_loss.detach(), pred_proxy.detach(), (x, coords, label, c, case_id)
    main_loss.backward()
    pred_grad = pred_proxy.grad.detach()

    num_replicas = len(slices)
    alpha_pamoe = float(getattr(args, 'alpha_pamoe', 0.0))
    scaler = loss_scaler._scaler
    optimizer.zero_grad(set_to_none=True)
    verify_replay = bool(getattr(args, 'virtual_dp_verify_replay', True)) and not bool(
        getattr(raw_model, '_virtual_dp_replay_verified', False)
    )
    replay_max_abs_diff = 0.0

    for replica_idx, shard in enumerate(slices):
        if start_states[replica_idx] is not None:
            torch.cuda.set_rng_state(start_states[replica_idx])
        with torch.cuda.amp.autocast(enabled=use_fp16):
            model_out = raw_model(x[shard], coords=coords[shard])
            _, pred, loss_pamoe, loss_router_reg, _, _ = _parse_model_output(model_out)
            if verify_replay:
                replay_max_abs_diff = max(
                    replay_max_abs_diff,
                    float((pred.detach() - detached_preds[replica_idx]).abs().max().item()),
                )
            surrogate = (pred * pred_grad[shard]).sum()
            if loss_pamoe is not None and alpha_pamoe > 0:
                surrogate = surrogate + (alpha_pamoe / num_replicas) * loss_pamoe.mean()
            if loss_router_reg is not None:
                surrogate = surrogate + loss_router_reg.mean() / num_replicas
        scaler.scale(surrogate).backward()
        if rng_states is not None:
            rng_states[replica_idx] = torch.cuda.get_rng_state().clone()

    if rng_states is not None:
        torch.cuda.set_rng_state(rng_states[0])
    grad_clip = getattr(args, 'grad_clip', None)
    scaler.unscale_(optimizer)
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    else:
        get_grad_norm_(model.parameters())
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if verify_replay:
        print(
            f'Virtual-DP replay check: max_abs_prediction_diff={replay_max_abs_diff:.3e}',
            flush=True,
        )
        if replay_max_abs_diff > float(getattr(args, 'virtual_dp_replay_tolerance', 1e-5)):
            warnings.warn(
                'Virtual-DP replay forward was not numerically identical. The gradient is an '
                'approximation of the original four-GPU DataParallel update.',
                RuntimeWarning,
            )
        raw_model._virtual_dp_replay_verified = True

    actual_loss = main_loss.detach()
    if detached_pamoe and alpha_pamoe > 0:
        actual_loss = actual_loss + alpha_pamoe * torch.stack(detached_pamoe).mean()
    if detached_router:
        actual_loss = actual_loss + torch.stack(detached_router).mean()
    return actual_loss, pred_proxy.detach(), (x, coords, label, c, case_id)


def crsd_is_active(args):
    return bool(getattr(args, 'crsd_enable', False)) and str(
        getattr(args, 'crsd_ablation_mode', 'crsd_full')
    ).lower() != 'baseline'


def _prepare_crsd_batch(datas, args):
    if len(datas) != 9:
        raise ValueError(f'CRSD training expects 9 collated fields, got {len(datas)}')
    teacher_x, teacher_coords, student_x, student_coords, label, c, case_id, teacher_idx, student_idx = datas
    if str(getattr(args, 'review_teacher_view', 'large')) == 'student':
        teacher_x, teacher_coords, teacher_idx = student_x, student_coords, student_idx
    teacher_counts = [int(item.shape[0]) for item in teacher_x]
    student_counts = [int(item.shape[0]) for item in student_x]
    overlaps, identical = [], []
    for t_idx, s_idx in zip(teacher_idx, student_idx):
        t_set, s_set = set(t_idx.tolist()), set(s_idx.tolist())
        overlaps.append(len(t_set.intersection(s_set)) / max(len(s_set), 1))
        identical.append(float(len(t_set) == len(s_set) and t_set == s_set))

    teacher_x = pad_sequence(teacher_x, batch_first=True, padding_value=0).cuda()
    teacher_coords = pad_sequence(teacher_coords, batch_first=True, padding_value=-1).cuda()
    student_x = pad_sequence(student_x, batch_first=True, padding_value=0).cuda()
    student_coords = pad_sequence(student_coords, batch_first=True, padding_value=-1).cuda()
    if getattr(args, "patch_budget_protocol", None) == "prefix20000_v1":
        from fullbag_support import record_inputs
        record_inputs(args, case_id, (student_coords[:, :, 0] >= 0).sum(1).tolist(),
                      teacher_counts=(teacher_coords[:, :, 0] >= 0).sum(1).tolist(),
                      padded_count=int(student_x.shape[1]), teacher_padded_count=int(teacher_x.shape[1]))
    label = torch.as_tensor(label, device=student_x.device)
    c = torch.as_tensor(c, device=student_x.device)
    view_stats = {
        'crsd_teacher_patch_count_mean': float(np.mean(teacher_counts)),
        'crsd_student_patch_count_mean': float(np.mean(student_counts)),
        'crsd_view_overlap_mean': float(np.mean(overlaps)),
        'crsd_identical_view_ratio': float(np.mean(identical)),
    }
    return teacher_x, teacher_coords, student_x, student_coords, label, c, case_id, view_stats


def _crsd_loss_modes(args):
    mode = str(getattr(args, 'crsd_ablation_mode', 'crsd_full')).lower()
    if mode not in {'pair_only', 'repr_only', 'crsd_full', 'full_all_pairs', 'full_censor_naive', 'full_raw_risk'}:
        raise ValueError(f'Unsupported CRSD ablation mode: {mode}')
    return mode, mode in {'pair_only', 'crsd_full', 'full_all_pairs', 'full_censor_naive', 'full_raw_risk'}, mode in {
        'repr_only', 'crsd_full', 'full_all_pairs', 'full_censor_naive', 'full_raw_risk'
    }


def _compute_crsd_global_loss(
    student_risk, teacher_risk, student_embedding, teacher_embedding,
    label, censorship, args, crsd_components, epoch, loss_fn,
):
    student_risk = student_risk.reshape(student_risk.shape[0], -1)
    teacher_risk = teacher_risk.reshape(teacher_risk.shape[0], -1)
    cox_loss = loss_fn(S=student_risk, c=censorship, event_time=label)
    mode, use_pair, use_repr = _crsd_loss_modes(args)
    zero = student_risk.sum() * 0.0
    pair_loss, pair_stats = zero, {
        'comparable_pair_count': 0.0,
        'teacher_correct_pair_count': 0.0,
        'distilled_pair_count': 0.0,
        'teacher_pair_accuracy': 0.0,
        'teacher_confidence_mean': 0.0,
    }
    if mode == 'full_raw_risk':
        # Only replace relative-risk distillation; retain representation,
        # EMA, view sampling, warmup, and the same distillation coefficient.
        pair_loss = torch.nn.functional.mse_loss(student_risk.float(), teacher_risk.detach().float())
    elif use_pair:
        pair_filter = 'all' if mode == 'full_all_pairs' else str(getattr(args, 'crsd_pair_filter', 'correct'))
        if mode == 'full_censor_naive':
            pair_filter = 'censor_naive'
        pair_loss, pair_stats = pairwise_risk_distillation_loss(
            student_risk, teacher_risk, label,
            censorship_to_event_indicator(censorship),
            teacher_temperature=float(getattr(args, 'crsd_teacher_temperature', 1.0)),
            student_temperature=float(getattr(args, 'crsd_student_temperature', 1.0)),
            pair_filter=pair_filter,
            confidence_gamma=float(getattr(args, 'crsd_confidence_gamma', 1.0)),
            min_pair_confidence=float(getattr(args, 'crsd_min_pair_confidence', 0.1)),
            target_mode=str(getattr(args, 'crsd_pair_target_mode', 'teacher_soft')),
        )

    repr_loss, repr_stats = zero, {'repr_cosine_mean': 0.0}
    if use_repr:
        repr_loss, repr_stats = representation_distillation_loss(
            student_embedding, teacher_embedding,
            crsd_components.get('student_projector'),
            crsd_components.get('teacher_projector'),
        )

    warmup = crsd_warmup_factor(
        int(epoch), int(getattr(args, 'crsd_start_epoch', 5)), int(getattr(args, 'crsd_ramp_epochs', 10))
    )
    pair_lambda = float(getattr(args, 'crsd_pair_lambda', 0.10)) * warmup if use_pair else 0.0
    repr_lambda = float(getattr(args, 'crsd_repr_lambda', 0.05)) * warmup if use_repr else 0.0
    aux_loss = pair_lambda * pair_loss + repr_lambda * repr_loss
    total = cox_loss + aux_loss
    stats = {
        'cox_loss': float(cox_loss.detach().item()),
        'crsd_pair_loss': float(pair_loss.detach().item()),
        'crsd_repr_loss': float(repr_loss.detach().item()),
        'crsd_total_aux_loss': float(aux_loss.detach().item()),
        'crsd_warmup_factor': float(warmup),
        'crsd_pair_lambda_effective': float(pair_lambda),
        'crsd_repr_lambda_effective': float(repr_lambda),
        **{f'crsd_{key}': float(value) for key, value in pair_stats.items()},
        **{f'crsd_{key}': float(value) for key, value in repr_stats.items()},
    }
    return total, stats


def _crsd_forward_output(raw_model, x, coords, use_fp16):
    with torch.cuda.amp.autocast(enabled=use_fp16):
        output = raw_model(x, coords=coords, return_slide_embedding=True)
    parsed = parse_survival_output(output)
    if parsed['slide_embedding'] is None:
        raise ValueError('CRSD requires the model to return slide_embedding')
    return parsed


def _update_crsd_ema(args, crsd_components, raw_student):
    step = int(crsd_components.get('global_step', 0))
    decay = update_model_and_projector(
        crsd_components['teacher_model'], raw_student,
        crsd_components.get('teacher_projector'), crsd_components.get('student_projector'),
        float(getattr(args, 'crsd_ema_decay', 0.995)), step,
        str(getattr(args, 'crsd_ema_schedule', 'warm')),
    )
    crsd_components['global_step'] = step + 1
    crsd_components['ema_decay_current'] = decay
    return decay


def _crsd_standard_train_step(
    model, datas, args, loss_fn, optimizer, loss_scaler, crsd_components, epoch, use_fp16=True
):
    teacher_x, teacher_coords, student_x, student_coords, label, c, case_id, view_stats = _prepare_crsd_batch(datas, args)
    raw_student = _unwrap_model(model)
    teacher_model = crsd_components['teacher_model']
    teacher_model.eval()
    with torch.no_grad():
        teacher_out = _crsd_forward_output(teacher_model, teacher_x, teacher_coords, use_fp16)
    student_out = _crsd_forward_output(raw_student, student_x, student_coords, use_fp16)
    loss, stats = _compute_crsd_global_loss(
        student_out['risk'], teacher_out['risk'], student_out['slide_embedding'],
        teacher_out['slide_embedding'], label, c, args, crsd_components, epoch, loss_fn,
    )
    aux = student_out['aux']
    pamoe_loss, router_loss = aux.get('loss_pamoe'), aux.get('loss_router_reg')
    if pamoe_loss is not None and float(getattr(args, 'alpha_pamoe', 0.0)) > 0:
        loss = loss + float(args.alpha_pamoe) * pamoe_loss.mean()
        stats['pamoe_loss'] = float(pamoe_loss.detach().mean().item())
    else:
        stats['pamoe_loss'] = 0.0
    if router_loss is not None:
        loss = loss + router_loss.mean()
    _set_graph_aux_on_args(args, aux.get('graph_aux'))
    grad_clip = getattr(args, 'grad_clip', None)
    parameters = list(model.parameters())
    if crsd_components.get('student_projector') is not None:
        parameters += list(crsd_components['student_projector'].parameters())
    loss_scaler(loss, optimizer, clip_grad=grad_clip, parameters=parameters)
    optimizer.zero_grad(set_to_none=True)
    stats.update(view_stats)
    stats['crsd_ema_decay_current'] = _update_crsd_ema(args, crsd_components, raw_student)
    stats['total_loss'] = float(loss.detach().item())
    dts = (student_x, student_coords, label, c, case_id)
    return loss.detach(), student_out['risk'].detach(), dts, stats


def _crsd_virtual_dp_replay_train_step(
    model, datas, args, loss_fn, optimizer, loss_scaler, crsd_components, epoch, use_fp16=True
):
    teacher_x, teacher_coords, student_x, student_coords, label, c, case_id, view_stats = _prepare_crsd_batch(datas, args)
    raw_student = _unwrap_model(model)
    teacher_model = crsd_components['teacher_model']
    configured_chunks = int(getattr(args, 'virtual_dp_chunks', 1))
    slices = _balanced_chunk_slices(student_x.shape[0], configured_chunks)
    preserve_rng = bool(getattr(args, 'virtual_dp_preserve_rng', True))
    rng_states = _virtual_dp_rng_states(raw_student, configured_chunks) if preserve_rng else None

    start_states, detached_student_risk, detached_student_embedding = [], [], []
    detached_teacher_risk, detached_teacher_embedding = [], []
    detached_pamoe, detached_router, graph_aux_list = [], [], []
    teacher_model.eval()
    for replica_idx, shard in enumerate(slices):
        with torch.no_grad():
            teacher_out = _crsd_forward_output(
                teacher_model, teacher_x[shard], teacher_coords[shard], use_fp16
            )
        detached_teacher_risk.append(teacher_out['risk'].detach())
        detached_teacher_embedding.append(teacher_out['slide_embedding'].detach())
        if rng_states is not None:
            torch.cuda.set_rng_state(rng_states[replica_idx])
            start_states.append(rng_states[replica_idx].clone())
        else:
            start_states.append(None)
        student_out = _crsd_forward_output(
            raw_student, student_x[shard], student_coords[shard], use_fp16
        )
        if rng_states is not None:
            rng_states[replica_idx] = torch.cuda.get_rng_state().clone()
        detached_student_risk.append(student_out['risk'].detach())
        detached_student_embedding.append(student_out['slide_embedding'].detach())
        aux = student_out['aux']
        graph_aux_list.append(aux.get('graph_aux'))
        if aux.get('loss_pamoe') is not None:
            detached_pamoe.append(aux['loss_pamoe'].detach().reshape(()))
        if aux.get('loss_router_reg') is not None:
            detached_router.append(aux['loss_router_reg'].detach().reshape(()))
        del student_out, teacher_out

    _set_graph_aux_on_args(args, _merge_graph_aux(graph_aux_list))
    risk_proxy = torch.cat(detached_student_risk, dim=0).detach().requires_grad_(True)
    embedding_proxy = torch.cat(detached_student_embedding, dim=0).detach().requires_grad_(True)
    teacher_risk_global = torch.cat(detached_teacher_risk, dim=0)
    teacher_embedding_global = torch.cat(detached_teacher_embedding, dim=0)
    global_loss, stats = _compute_crsd_global_loss(
        risk_proxy, teacher_risk_global, embedding_proxy, teacher_embedding_global,
        label, c, args, crsd_components, epoch, loss_fn,
    )

    scaler = loss_scaler._scaler
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(global_loss).backward()
    risk_grad = risk_proxy.grad.detach()
    embedding_grad = (
        embedding_proxy.grad.detach() if embedding_proxy.grad is not None
        else torch.zeros_like(embedding_proxy)
    )
    current_scale = float(scaler.get_scale())
    verify_replay = bool(getattr(args, 'virtual_dp_verify_replay', True)) and not bool(
        getattr(raw_student, '_virtual_dp_replay_verified', False)
    )
    replay_max_abs_diff = 0.0
    alpha_pamoe = float(getattr(args, 'alpha_pamoe', 0.0))
    num_replicas = len(slices)
    for replica_idx, shard in enumerate(slices):
        if start_states[replica_idx] is not None:
            torch.cuda.set_rng_state(start_states[replica_idx])
        student_out = _crsd_forward_output(
            raw_student, student_x[shard], student_coords[shard], use_fp16
        )
        if verify_replay:
            replay_max_abs_diff = max(
                replay_max_abs_diff,
                float((student_out['risk'].detach() - detached_student_risk[replica_idx]).abs().max().item()),
                float((student_out['slide_embedding'].detach() - detached_student_embedding[replica_idx]).abs().max().item()),
            )
        surrogate = (
            (student_out['risk'] * risk_grad[shard]).sum()
            + (student_out['slide_embedding'] * embedding_grad[shard]).sum()
        )
        aux = student_out['aux']
        if aux.get('loss_pamoe') is not None and alpha_pamoe > 0:
            surrogate = surrogate + current_scale * (alpha_pamoe / num_replicas) * aux['loss_pamoe'].mean()
        if aux.get('loss_router_reg') is not None:
            surrogate = surrogate + current_scale * aux['loss_router_reg'].mean() / num_replicas
        surrogate.backward()
        if rng_states is not None:
            rng_states[replica_idx] = torch.cuda.get_rng_state().clone()

    if rng_states is not None:
        torch.cuda.set_rng_state(rng_states[0])
    scaler.unscale_(optimizer)
    parameters = list(model.parameters())
    if crsd_components.get('student_projector') is not None:
        parameters += list(crsd_components['student_projector'].parameters())
    grad_clip = getattr(args, 'grad_clip', None)
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
    else:
        get_grad_norm_(parameters)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if verify_replay:
        print(f'Virtual-DP CRSD replay check: max_abs_output_diff={replay_max_abs_diff:.3e}', flush=True)
        if replay_max_abs_diff > float(getattr(args, 'virtual_dp_replay_tolerance', 1e-5)):
            warnings.warn('Virtual-DP CRSD replay was not numerically identical.', RuntimeWarning)
        raw_student._virtual_dp_replay_verified = True

    actual_loss = global_loss.detach()
    if detached_pamoe and alpha_pamoe > 0:
        actual_loss = actual_loss + alpha_pamoe * torch.stack(detached_pamoe).mean()
        stats['pamoe_loss'] = float(torch.stack(detached_pamoe).mean().item())
    else:
        stats['pamoe_loss'] = 0.0
    if detached_router:
        actual_loss = actual_loss + torch.stack(detached_router).mean()
    stats.update(view_stats)
    stats['crsd_ema_decay_current'] = _update_crsd_ema(args, crsd_components, raw_student)
    stats['total_loss'] = float(actual_loss.item())
    stats['crsd_global_batch_size'] = float(risk_proxy.shape[0])
    dts = (student_x, student_coords, label, c, case_id)
    return actual_loss, risk_proxy.detach(), dts, stats


def forward_model(model, datas, args, loss_fn, max_patch_num=20000, use_fp16=True):
    x, coords, label, c, case_id = _prepare_patch_batch(datas, args, max_patch_num)
    if int(getattr(args, 'virtual_dp_chunks', 1)) > 1:
        pred, loss_pamoe, loss_router_reg, graph_aux = _virtual_dp_forward(
            model, x, coords, args, use_fp16=use_fp16
        )
    else:
        with torch.cuda.amp.autocast(enabled=use_fp16):
            model_out = model(x, coords=coords)
            _, pred, loss_pamoe, loss_router_reg, graph_aux, _ = _parse_model_output(model_out)
    _set_graph_aux_on_args(args, graph_aux)

    if (not torch.isfinite(pred).all()):
        return None, pred, (x, coords, label, c, case_id)
    if loss_fn is not None:
        if args.task == 'survival':
            loss = loss_fn(S=pred, c=c, event_time=label)
        else:
            loss = loss_fn(pred, label)
    else:
        loss = None
    if (loss is not None) and (loss_pamoe is not None) and (args.alpha_pamoe > 0):
        loss = loss + args.alpha_pamoe * loss_pamoe.mean()
    if (loss is not None) and (loss_router_reg is not None):
        loss = loss + loss_router_reg.mean()
    return loss, pred, (x, coords, label, c, case_id)

def _graph_logs_to_float(logs):
    if not logs:
        return {}
    out = {}
    for key, value in logs.items():
        if torch.is_tensor(value):
            out[key] = float(value.detach().float().mean().cpu())
        else:
            out[key] = float(value)
    return out


def _append_review2_pair_diagnostics(args, epoch, batch_idx, batch_size, crsd_logs):
    """Opt-in serialization of existing global-batch CRSD stats; no tensor work."""
    output_dir = os.environ.get('REVIEW2_PAIR_DIAGNOSTICS_DIR')
    if not output_dir:
        return
    # These counts were computed once from the concatenated patient batch by
    # _compute_crsd_global_loss, including in virtual-DP replay.  Do not
    # recompute pair masks or inspect patient identifiers here.
    stats = {str(key): float(value) for key, value in crsd_logs.items()}
    finite_status = all(math.isfinite(value) for value in stats.values())
    if not finite_status:
        raise ValueError('Reviewer 2 pair diagnostics contain non-finite CRSD statistics')
    retained = int(stats['crsd_distilled_pair_count'])
    repr_coefficient = stats['crsd_repr_lambda_effective']
    repr_weighted = repr_coefficient * stats['crsd_repr_loss']
    record = {
        'schema': 'reviewer2_pairs_v1',
        'fold': int(args._review2_diagnostics_fold),
        'epoch': int(epoch),
        'batch_idx': int(batch_idx),
        'batch_size': int(batch_size),
        'count_scope': 'global_patient_batch_before_virtual_chunks',
        'crsd_ablation_mode': str(getattr(args, 'crsd_ablation_mode', 'crsd_full')),
        'virtual_dp_chunks': int(getattr(args, 'virtual_dp_chunks', 1)),
        'comparable_pair_count': int(stats['crsd_comparable_pair_count']),
        'teacher_correct_pair_count': int(stats['crsd_teacher_correct_pair_count']),
        'retained_pair_count': retained,
        'zero_retained_pairs': retained == 0,
        'finite_status': finite_status,
        'repr_weighted_loss': repr_weighted,
        'repr_active': repr_coefficient > 0.0,
        'repr_nonzero_contribution': repr_weighted > 0.0,
        **stats,
    }
    # Serialize before opening the file so malformed/non-finite diagnostics
    # fail explicitly rather than leaving a partial JSONL record.
    line = json.dumps(record, ensure_ascii=True, allow_nan=False, sort_keys=True)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'fold_{record["fold"]}.jsonl')
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(line + '\n')


def train_loop_survival(epoch, model, loader, optimizer, args, writer=None,
                        loss_fn=None, gc=16, loss_scaler=None, bar=True,
                        crsd_components=None):
    model.train()
    if hasattr(loader.dataset, 'set_epoch'):
        loader.dataset.set_epoch(epoch)
    if crsd_components is not None and crsd_components.get('student_projector') is not None:
        crsd_components['student_projector'].train()
    train_loss = 0.
    all_pred_scores, all_censorships, all_ground_truth = [], [], []
    grad_clip = getattr(args, 'grad_clip', None)
    if bar == True:
        loader = tqdm.tqdm(loader)

    max_patch_num = getattr(args, 'max_patch_num', 20000)
    graph_log_sums = {}
    graph_log_count = 0
    crsd_log_sums = {}
    crsd_log_count = 0
    for batch_idx, datas in enumerate(loader):
        if not datas:
            continue
        virtual_chunks = int(getattr(args, 'virtual_dp_chunks', 1))
        virtual_mode = str(getattr(args, 'virtual_dp_mode', 'replay')).lower()
        used_virtual_replay = virtual_chunks > 1 and virtual_mode == 'replay'
        if crsd_is_active(args):
            if crsd_components is None:
                raise ValueError('CRSD is enabled but CRSD components were not initialized')
            if used_virtual_replay:
                loss, pred, dts, crsd_logs = _crsd_virtual_dp_replay_train_step(
                    model, datas, args, loss_fn, optimizer, loss_scaler,
                    crsd_components, epoch, use_fp16=args.use_fp16,
                )
            else:
                loss, pred, dts, crsd_logs = _crsd_standard_train_step(
                    model, datas, args, loss_fn, optimizer, loss_scaler,
                    crsd_components, epoch, use_fp16=args.use_fp16,
                )
            crsd_log_count += 1
            for key, value in crsd_logs.items():
                crsd_log_sums[key] = crsd_log_sums.get(key, 0.0) + float(value)
        elif used_virtual_replay:
            loss, pred, dts = _virtual_dp_replay_train_step(
                model, datas, args, loss_fn, optimizer, loss_scaler,
                max_patch_num=max_patch_num, use_fp16=args.use_fp16
            )
        else:
            loss, pred, dts = forward_model(
                model, datas, args, loss_fn, max_patch_num, use_fp16=args.use_fp16
            )
        graph_logs = _graph_logs_to_float(getattr(args, '_latest_expert_graph_logs', None))
        if graph_logs:
            graph_log_count += 1
            for key, value in graph_logs.items():
                graph_log_sums[key] = graph_log_sums.get(key, 0.0) + value
        if (not torch.isfinite(pred).all()):
            print('error: train out nan')
            raise RuntimeError('Nonfinite training loss/prediction; no skipped batches')
        if not torch.isfinite(loss):
            # print('loss nan')
            raise RuntimeError('Nonfinite training loss/prediction; no skipped batches')
        x, coords, label, c, case_id = dts
        if crsd_is_active(args):
            _append_review2_pair_diagnostics(
                args, epoch, batch_idx, pred.shape[0], crsd_logs,
            )

        if not used_virtual_replay and not crsd_is_active(args):
            loss_scaler(loss, optimizer, clip_grad=grad_clip, parameters=model.parameters())
            optimizer.zero_grad()

        from review3_inputs import record_batch
        record_batch(args, epoch, batch_idx, datas)
        loss_value = loss.item()
        if pred.shape[1] == 1:
            pred = pred.detach().cpu().numpy()
        else:
            pred = pred.detach()
            # pred = F.softmax(pred, dim=1)
            pred = pred.cpu().numpy()
        train_loss += loss_value

        # print('pred.shape', pred.shape)

        # all_pred_scores.extend(pred.flatten())
        all_pred_scores.extend(pred)
        all_ground_truth.extend(label.cpu().numpy().flatten())
        all_censorships.extend(c.cpu().numpy().flatten())

    # calculate loss and error for epoch
    train_loss /= len(all_pred_scores)

    if args.task == 'survival':
        c_index, c_index_all = cindex_metric_train(all_pred_scores, all_censorships, all_ground_truth, epoch,
                                                   train_loss)
        if writer:
            writer.add_scalar('train/loss', train_loss, epoch)
            writer.add_scalar('train/c_index', c_index, epoch)
            for key, value in graph_log_sums.items():
                writer.add_scalar(f'train/{key}', value / max(graph_log_count, 1), epoch)
            for key, value in crsd_log_sums.items():
                writer.add_scalar(f'train/{key}', value / max(crsd_log_count, 1), epoch)
    else:
        train_results = acc_metric_train(all_pred_scores, all_censorships, all_ground_truth,
                                         epoch, train_loss, num_class=args.num_classes)
        if writer:
            writer.add_scalar('train/acc', train_results['acc'], epoch)
            writer.add_scalar('train/bacc', train_results['bacc'], epoch)
            writer.add_scalar('train/aucroc', train_results['aucroc'], epoch)

    epoch_crsd_stats = {
        key: value / max(crsd_log_count, 1) for key, value in crsd_log_sums.items()
    }
    if epoch_crsd_stats:
        print('CRSD train:', ' '.join(f'{key}={value:.4f}' for key, value in epoch_crsd_stats.items()), flush=True)
    return epoch_crsd_stats


def validate_survival(epoch, model, loader, args, early_stopping=None,
                      writer=None, results_dir=None, cur=None,
                      bar=True, mode='val', checkpoint_state=None):
    _, metrics_dict = summary_survival(model, loader, args, bar=bar, mode=mode,
                                       get_patient_results=False, epoch=epoch, verbose=True)

    if args.task == 'survival':
        c_index = metrics_dict[f'{mode}_cindex']
        c_index_all = metrics_dict[f'{mode}_cindex_all']
        all_cindex = [c_index, c_index_all]
        in_met = all_cindex
        if writer:
            writer.add_scalar(f'{mode}/c-index', c_index, epoch)
            for key, value in metrics_dict.items():
                if key.startswith(f'{mode}_expert_graph_'):
                    writer.add_scalar(f'{mode}/{key[len(mode) + 1:]}', value, epoch)
    else:
        in_met = metrics_dict[f'{mode}_bacc']
        # in_met = metrics_dict[f'{mode}_loss']
        if writer:
            writer.add_scalar(f'{mode}/ce_loss', metrics_dict[f'{mode}_loss'], epoch)
            writer.add_scalar(f'{mode}/acc', metrics_dict[f'{mode}_acc'], epoch)
            writer.add_scalar(f'{mode}/precision', metrics_dict[f'{mode}_precision'], epoch)
            writer.add_scalar(f'{mode}/aucroc', metrics_dict[f'{mode}_aucroc'], epoch)

    if early_stopping:
        assert results_dir
        selected_path = os.path.join(results_dir, f's_{cur}_maxcindex_checkpoint.pt')
        previous_mtime = os.stat(selected_path).st_mtime_ns if os.path.exists(selected_path) else None
        early_stopping(epoch, in_met, model,
                       ckpt_name=os.path.join(results_dir, f"s_{cur}_maxcindex_checkpoint.pt"),
                       checkpoint_state=checkpoint_state)
        if os.path.exists(selected_path) and os.stat(selected_path).st_mtime_ns != previous_mtime:
            from review3_inputs import checkpoint_metadata
            checkpoint_metadata(selected_path,args,epoch)

        if early_stopping.early_stop:
            print("Early stopping", flush=True)
            return True
    return False


def summary_survival(model, loader, args, bar=True, mode='val', get_patient_results=True,
                     epoch='summary_survival', verbose=False, results_dir=None, cur=None):
    model.eval()
    all_pred_scores, all_censorships, all_ground_truth = [], [], []
    patient_results = {}
    graph_log_sums = {}
    graph_log_count = 0
    graph_diagnostics_to_save = []
    if bar == True:
        loader = tqdm.tqdm(loader)
    for batch_idx, datas in enumerate(loader):
        if not datas:
            continue
        with torch.no_grad():
            max_patch_num = getattr(args, 'max_patch_num_eval', getattr(args, 'max_patch_num', 20000))
            _, pred, dts = forward_model(model, datas, args, loss_fn=None, max_patch_num=max_patch_num,
                                         use_fp16=args.use_fp16)
        graph_logs = _graph_logs_to_float(getattr(args, '_latest_expert_graph_logs', None))
        if graph_logs:
            graph_log_count += 1
            for key, value in graph_logs.items():
                graph_log_sums[key] = graph_log_sums.get(key, 0.0) + value
        if (not torch.isfinite(pred).all()):
            raise RuntimeError('Nonfinite evaluation prediction; no skipped patients')
        x, coords, label, c, case_id = dts

        # pred = pred.cpu().numpy()
        if pred.shape[1] == 1:
            pred = pred.detach().cpu().numpy()
        else:
            pred = pred.detach()
            # pred = F.softmax(pred, dim=1)
            pred = pred.cpu().numpy()

        # all_pred_scores.extend(pred.flatten())
        all_pred_scores.extend(pred)
        all_censorships.extend(c.cpu().numpy())
        all_ground_truth.extend(label.cpu().numpy())

        if get_patient_results:
            graph_diag = getattr(args, '_latest_expert_graph_diagnostics', None)
            for idx, cd in enumerate(case_id):
                pred_t = pred[idx]
                patient_entry = {
                    'pred': pred_t,
                    'label': label[idx].detach().cpu(),
                    'censorship': c[idx].detach().cpu()
                }
                if graph_diag is not None:
                    graph_entry = {
                        'slide_id': cd,
                        'adjacency': graph_diag['adjacency'][idx].detach().cpu(),
                        'expert_pool_weights': graph_diag['expert_pool_weights'][idx].detach().cpu(),
                        'expert_valid_mask': graph_diag['expert_valid_mask'][idx].detach().cpu(),
                    }
                    patient_entry['expert_graph'] = graph_entry
                    graph_diagnostics_to_save.append(graph_entry)
                patient_results.update({
                    cd: patient_entry
                })

    if args.task == 'survival':
        c_index, c_index_all = cindex_metric_val(all_pred_scores, all_censorships, all_ground_truth,
                                                 epoch, mode=mode, verbose=verbose)
        metrics_dict = {
            f'{mode}_cindex': c_index,
            f'{mode}_cindex_all': c_index_all,
        }
    else:
        metrics_dict = acc_metric_val(all_pred_scores, all_censorships, all_ground_truth, epoch,
                                      num_class=args.num_classes, verbose=verbose, mode=mode)
    metrics_dict = OrderedDict(metrics_dict)
    for key, value in graph_log_sums.items():
        metrics_dict[f'{mode}_{key}'] = value / max(graph_log_count, 1)
    if graph_diagnostics_to_save and results_dir is not None and cur is not None:
        diag_path = os.path.join(
            results_dir,
            f"expert_graph_diagnostics_fold{cur}_seed{getattr(args, 'seed', 'NA')}_{mode}.pt",
        )
        torch.save(graph_diagnostics_to_save, diag_path)
    return patient_results, metrics_dict
