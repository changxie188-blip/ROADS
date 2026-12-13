"""Checkpoint helpers that preserve legacy model-only checkpoints."""

from __future__ import annotations

from typing import Dict, Optional

import torch


CRSD_CONFIG_KEYS = (
    'crsd_ablation_mode', 'crsd_teacher_max_patches', 'crsd_student_ratio',
    'crsd_min_student_patches', 'crsd_view_sampling', 'crsd_ema_decay',
    'crsd_ema_schedule', 'crsd_teacher_temperature', 'crsd_student_temperature',
    'crsd_pair_filter', 'crsd_min_pair_confidence', 'crsd_confidence_gamma',
    'crsd_pair_lambda', 'crsd_repr_lambda', 'crsd_start_epoch', 'crsd_ramp_epochs',
    'crsd_use_projector', 'crsd_projector_hidden_dim', 'crsd_projector_dim',
)


def crsd_config_snapshot(args) -> Dict[str, object]:
    return {key: getattr(args, key) for key in CRSD_CONFIG_KEYS}


def build_crsd_checkpoint(
    model, teacher_model, student_projector, teacher_projector,
    optimizer, scheduler, scaler, crsd_components, args, epoch, fold,
    scheduler_step_pending=False,
) -> Dict[str, object]:
    return {
        'format_version': 1,
        'student_model': model.state_dict(),
        'ema_teacher_model': teacher_model.state_dict(),
        'student_projector': student_projector.state_dict() if student_projector is not None else None,
        'ema_teacher_projector': teacher_projector.state_dict() if teacher_projector is not None else None,
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scheduler_step_pending': bool(scheduler_step_pending),
        'scaler': scaler.state_dict(),
        'global_step': int(crsd_components.get('global_step', 0)),
        'current_epoch': int(epoch),
        'ema_decay': float(getattr(args, 'crsd_ema_decay', 0.995)),
        'ema_decay_current': float(crsd_components.get('ema_decay_current', 0.0)),
        'crsd_config': crsd_config_snapshot(args),
        'view_sampling_config': {
            'teacher_max_patches': int(args.crsd_teacher_max_patches),
            'student_ratio': float(args.crsd_student_ratio),
            'min_student_patches': int(args.crsd_min_student_patches),
            'sampling': str(args.crsd_view_sampling),
        },
        'fold': int(fold),
        'seed': int(args.seed),
        'model_type': str(args.model_type),
    }


def _validate_config(checkpoint, args, fold):
    errors = []
    if int(checkpoint.get('fold', fold)) != int(fold):
        errors.append(f"fold checkpoint={checkpoint.get('fold')} current={fold}")
    if int(checkpoint.get('seed', args.seed)) != int(args.seed):
        errors.append(f"seed checkpoint={checkpoint.get('seed')} current={args.seed}")
    stored = checkpoint.get('crsd_config') or {}
    current = crsd_config_snapshot(args)
    for key, current_value in current.items():
        if key in stored and stored[key] != current_value:
            errors.append(f"{key} checkpoint={stored[key]!r} current={current_value!r}")
    if errors:
        raise ValueError('CRSD resume configuration mismatch: ' + '; '.join(errors))


def load_crsd_checkpoint(
    path, model, teacher_model, student_projector, teacher_projector,
    optimizer, scheduler, scaler, crsd_components, args, fold,
) -> int:
    checkpoint = torch.load(path, map_location='cpu')
    if not (isinstance(checkpoint, dict) and 'student_model' in checkpoint):
        model.load_state_dict(checkpoint)
        raw_student = model.module if hasattr(model, 'module') else model
        teacher_model.load_state_dict(raw_student.state_dict())
        print(
            f'[CRSD] Legacy model-only checkpoint loaded from {path}; '
            'EMA teacher was initialized from the student weights.', flush=True,
        )
        return 1

    _validate_config(checkpoint, args, fold)
    model.load_state_dict(checkpoint['student_model'])
    teacher_model.load_state_dict(checkpoint['ema_teacher_model'])
    if student_projector is not None:
        if checkpoint.get('student_projector') is None or checkpoint.get('ema_teacher_projector') is None:
            raise ValueError('CRSD checkpoint is missing projector state')
        student_projector.load_state_dict(checkpoint['student_projector'])
        teacher_projector.load_state_dict(checkpoint['ema_teacher_projector'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    if bool(checkpoint.get('scheduler_step_pending', False)):
        scheduler.step()
    scaler.load_state_dict(checkpoint['scaler'])
    crsd_components['global_step'] = int(checkpoint.get('global_step', 0))
    crsd_components['ema_decay_current'] = float(checkpoint.get('ema_decay_current', 0.0))
    start_epoch = int(checkpoint.get('current_epoch', 0)) + 1
    print(f'[CRSD] Resumed complete checkpoint {path} at epoch {start_epoch}', flush=True)
    return start_epoch


def load_best_student_checkpoint(path, model):
    checkpoint = torch.load(path, map_location='cpu')
    state = checkpoint['student_model'] if isinstance(checkpoint, dict) and 'student_model' in checkpoint else checkpoint
    model.load_state_dict(state)
