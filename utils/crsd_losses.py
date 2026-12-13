"""Censoring-aware risk-set and same-patient representation losses."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def censorship_to_event_indicator(censorship: torch.Tensor) -> torch.Tensor:
    """Convert repository semantics (0=event, 1=right-censored) to 1=event."""
    censorship = torch.as_tensor(censorship)
    if not torch.all((censorship == 0) | (censorship == 1)):
        raise ValueError("censorship must contain only 0 (event) or 1 (right-censored)")
    return (1 - censorship).to(dtype=torch.bool)


def build_comparable_pair_mask(
    survival_times: torch.Tensor, event_indicators: torch.Tensor
) -> Tuple[torch.Tensor, int]:
    times = torch.as_tensor(survival_times).reshape(-1)
    events = torch.as_tensor(event_indicators, device=times.device).reshape(-1).bool()
    if times.numel() != events.numel():
        raise ValueError("survival_times and event_indicators must have the same length")
    # Ordered pair (i, j): i had an observed event strictly before j's last
    # observed time, so i is known to have shorter survival than j.
    mask = events[:, None] & (times[:, None] < times[None, :])
    mask.fill_diagonal_(False)
    return mask, int(mask.sum().item())


def pairwise_risk_distillation_loss(
    student_risk: torch.Tensor,
    teacher_risk: torch.Tensor,
    survival_times: torch.Tensor,
    event_indicators: torch.Tensor,
    teacher_temperature: float = 1.0,
    student_temperature: float = 1.0,
    pair_filter: str = "correct",
    confidence_gamma: float = 1.0,
    min_pair_confidence: float = 0.1,
    eps: float = 1e-8,
    target_mode: str = "teacher_soft",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    # Review control: change ONLY the pair target for hard_teacher_matched.
    # hard_all_comparable is a separate supervised-ranking comparator: it
    # uses every censor-valid ordered pair and unit weights, not teacher
    # filtering or teacher-derived confidence weights. Repr/EMA are external.
    if target_mode not in {"teacher_soft", "hard_teacher_matched", "hard_all_comparable"}:
        raise ValueError(f"Unsupported CRSD pair target_mode: {target_mode}")
    if target_mode == "hard_teacher_matched" and pair_filter != "correct":
        raise ValueError("hard_teacher_matched requires pair_filter=correct")
    if target_mode != "teacher_soft" and pair_filter == "censor_naive":
        raise ValueError("Hard-label controls require censor-valid pair ordering")
    if teacher_temperature <= 0 or student_temperature <= 0:
        raise ValueError("CRSD temperatures must be positive")
    if confidence_gamma < 0:
        raise ValueError("confidence_gamma must be non-negative")
    if pair_filter not in {"correct", "all", "censor_naive"}:
        raise ValueError(f"Unsupported pair_filter: {pair_filter}")

    s = student_risk.reshape(-1).float()
    t = teacher_risk.detach().reshape(-1).float().to(s.device)
    mask, comparable_count = build_comparable_pair_mask(survival_times.to(s.device), event_indicators.to(s.device))
    if pair_filter == "censor_naive":
        # Distil every ordered non-self pair, including pairs whose survival
        # ordering is unidentifiable under censoring. Teacher confidence and
        # temperature remain identical to the censor-aware-all comparator.
        mask = ~torch.eye(s.numel(), dtype=torch.bool, device=s.device)
        comparable_count = int(mask.sum().item())
    zero = s.sum() * 0.0
    if comparable_count == 0:
        return zero, {
            "comparable_pair_count": 0.0,
            "teacher_correct_pair_count": 0.0,
            "distilled_pair_count": 0.0,
            "teacher_pair_accuracy": 0.0,
            "teacher_confidence_mean": 0.0,
        }

    teacher_logits = (t[:, None] - t[None, :]) / float(teacher_temperature)
    student_logits = (s[:, None] - s[None, :]) / float(student_temperature)
    teacher_prob = torch.sigmoid(teacher_logits).detach()
    correct = teacher_prob > 0.5
    confidence = (2.0 * (teacher_prob - 0.5).abs()).clamp_(0.0, 1.0)
    comparable_conf = confidence[mask]
    teacher_correct_count = int((correct & mask).sum().item())
    distilled_mask = mask & (confidence >= float(min_pair_confidence))
    if pair_filter == "correct":
        distilled_mask &= correct
    if target_mode == "hard_all_comparable":
        distilled_mask = mask
    distilled_count = int(distilled_mask.sum().item())
    stats = {
        "comparable_pair_count": float(comparable_count),
        "teacher_correct_pair_count": float(teacher_correct_count),
        "distilled_pair_count": float(distilled_count),
        "teacher_pair_accuracy": float(teacher_correct_count / max(comparable_count, 1)),
        "teacher_confidence_mean": float(comparable_conf.mean().item()),
    }
    if distilled_count == 0:
        return zero, stats

    targets = teacher_prob[distilled_mask]
    if target_mode != "teacher_soft":
        # Every ordered censor-valid pair has i observed before j, hence
        # the supervised direction is r_i > r_j and the hard target is one.
        targets = torch.ones_like(targets)
    raw = F.binary_cross_entropy_with_logits(
        student_logits[distilled_mask], targets, reduction="none"
    )
    weights = confidence[distilled_mask].pow(float(confidence_gamma)).detach()
    if target_mode == "hard_all_comparable":
        weights = torch.ones_like(weights)
    loss = (weights * raw).sum() / weights.sum().clamp_min(float(eps))
    return loss, stats


def representation_distillation_loss(
    student_embedding: torch.Tensor,
    teacher_embedding: torch.Tensor,
    student_projector: Optional[torch.nn.Module] = None,
    teacher_projector: Optional[torch.nn.Module] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    student_embedding = student_embedding.float()
    teacher_embedding = teacher_embedding.detach().float()
    if student_projector is not None or teacher_projector is not None:
        if student_projector is None or teacher_projector is None:
            raise ValueError("Both CRSD projectors are required when projection is enabled")
        student_embedding = student_projector(student_embedding)
        with torch.no_grad():
            teacher_embedding = teacher_projector(teacher_embedding)
    z_student = F.normalize(student_embedding.float(), dim=-1, eps=1e-8)
    z_teacher = F.normalize(teacher_embedding.detach().float(), dim=-1, eps=1e-8)
    cosine = F.cosine_similarity(z_student, z_teacher, dim=-1)
    return (1.0 - cosine).mean(), {"repr_cosine_mean": float(cosine.detach().mean().item())}


def crsd_warmup_factor(epoch: int, start_epoch: int = 5, ramp_epochs: int = 10) -> float:
    if epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return min(1.0, max(0.0, (float(epoch) - float(start_epoch)) / float(ramp_epochs)))

