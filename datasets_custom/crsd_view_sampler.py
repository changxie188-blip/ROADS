"""Deterministic two-view patch sampling for CRSD.

The sampler is deliberately independent of PAMoE routing and RTIG.  It only
selects aligned feature/coordinate rows from one patient's original patch pool.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, Hashable

import torch


@dataclass(frozen=True)
class CRSDViewConfig:
    teacher_max_patches: int = 4096
    student_ratio: float = 0.75
    min_student_patches: int = 128
    sampling: str = "subset"
    seed: int = 1
    fold: int = 0

    def validate(self) -> None:
        if self.teacher_max_patches < 1:
            raise ValueError("teacher_max_patches must be >= 1")
        if not 0 < self.student_ratio <= 1:
            raise ValueError("student_ratio must be in (0, 1]")
        if self.min_student_patches < 1:
            raise ValueError("min_student_patches must be >= 1")
        if self.sampling not in {"subset", "independent"}:
            raise ValueError(f"Unsupported CRSD view sampling mode: {self.sampling}")


def _stable_seed(global_seed: int, epoch: int, fold: int, case_id: Hashable, view: str) -> int:
    payload = f"{int(global_seed)}|{int(epoch)}|{int(fold)}|{case_id}|{view}".encode("utf-8")
    # torch.Generator accepts a signed 64-bit seed.  A cryptographic digest
    # avoids Python's process-randomized hash and is stable across workers.
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


class CRSDViewSampler:
    def __init__(self, config: CRSDViewConfig):
        config.validate()
        self.config = config
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _randperm(self, n: int, case_id: Hashable, view: str) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            _stable_seed(self.config.seed, self.epoch, self.config.fold, case_id, view)
        )
        return torch.randperm(n, generator=generator)

    def __call__(self, features: torch.Tensor, coords: torch.Tensor, case_id: Hashable) -> Dict[str, object]:
        if features.ndim != 2:
            raise ValueError(f"features must have shape [N, D], got {tuple(features.shape)}")
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords must have shape [N, 2], got {tuple(coords.shape)}")
        if features.shape[0] != coords.shape[0]:
            raise ValueError("feature and coordinate patch counts differ")
        n_patches = int(features.shape[0])
        if n_patches < 1:
            raise ValueError(f"CRSD does not allow an empty patch view (case_id={case_id})")

        teacher_count = min(n_patches, self.config.teacher_max_patches)
        if n_patches > teacher_count:
            teacher_indices = self._randperm(n_patches, case_id, "teacher")[:teacher_count]
        else:
            teacher_indices = torch.arange(n_patches, dtype=torch.long)

        requested_student = max(
            self.config.min_student_patches,
            int(math.ceil(teacher_count * self.config.student_ratio)),
        )
        student_count = max(1, min(teacher_count, requested_student))
        if self.config.sampling == "subset":
            subset_order = self._randperm(teacher_count, case_id, "student_subset")[:student_count]
            student_indices = teacher_indices.index_select(0, subset_order)
        else:
            student_indices = self._randperm(n_patches, case_id, "student_independent")[:student_count]

        teacher_set = set(teacher_indices.tolist())
        student_set = set(student_indices.tolist())
        intersection = len(teacher_set.intersection(student_set))
        overlap = intersection / max(len(student_set), 1)
        identical = teacher_count == student_count and teacher_set == student_set

        return {
            "teacher_features": features.index_select(0, teacher_indices),
            "teacher_coords": coords.index_select(0, teacher_indices),
            "teacher_indices": teacher_indices,
            "student_features": features.index_select(0, student_indices),
            "student_coords": coords.index_select(0, student_indices),
            "student_indices": student_indices,
            "teacher_count": teacher_count,
            "student_count": student_count,
            "overlap": float(overlap),
            "identical": bool(identical),
        }

