"""EMA teacher construction and updates for CRSD."""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


def freeze_teacher(module: nn.Module) -> nn.Module:
    module.requires_grad_(False)
    module.eval()
    return module


def make_ema_teacher(student: nn.Module) -> nn.Module:
    teacher = copy.deepcopy(student)
    teacher.load_state_dict(student.state_dict())
    return freeze_teacher(teacher)


def ema_decay_for_step(configured_decay: float, global_step: int, schedule: str = "warm") -> float:
    configured_decay = float(configured_decay)
    if not 0.0 <= configured_decay < 1.0:
        raise ValueError("EMA decay must be in [0, 1)")
    if schedule == "constant":
        return configured_decay
    if schedule != "warm":
        raise ValueError(f"Unsupported EMA schedule: {schedule}")
    return min(configured_decay, 1.0 - 1.0 / (int(global_step) + 1.0))


@torch.no_grad()
def update_ema_teacher(
    teacher: nn.Module,
    student: nn.Module,
    configured_decay: float,
    global_step: int,
    schedule: str = "warm",
) -> float:
    decay = ema_decay_for_step(configured_decay, global_step, schedule)
    teacher_params = dict(teacher.named_parameters())
    student_params = dict(student.named_parameters())
    if teacher_params.keys() != student_params.keys():
        raise ValueError("EMA teacher/student parameter structures do not match")
    for name, teacher_value in teacher_params.items():
        student_value = student_params[name].detach()
        teacher_value.mul_(decay).add_(student_value, alpha=1.0 - decay)

    teacher_buffers = dict(teacher.named_buffers())
    student_buffers = dict(student.named_buffers())
    if teacher_buffers.keys() != student_buffers.keys():
        raise ValueError("EMA teacher/student buffer structures do not match")
    for name, teacher_value in teacher_buffers.items():
        student_value = student_buffers[name].detach()
        if torch.is_floating_point(teacher_value):
            teacher_value.mul_(decay).add_(student_value, alpha=1.0 - decay)
        else:
            teacher_value.copy_(student_value)
    teacher.eval()
    return decay


@torch.no_grad()
def update_model_and_projector(
    teacher_model: nn.Module,
    student_model: nn.Module,
    teacher_projector: Optional[nn.Module],
    student_projector: Optional[nn.Module],
    configured_decay: float,
    global_step: int,
    schedule: str,
) -> float:
    decay = update_ema_teacher(
        teacher_model, student_model, configured_decay, global_step, schedule
    )
    if teacher_projector is not None or student_projector is not None:
        if teacher_projector is None or student_projector is None:
            raise ValueError("Teacher and student projector must either both exist or both be None")
        update_ema_teacher(
            teacher_projector, student_projector, configured_decay, global_step, schedule
        )
    return decay

