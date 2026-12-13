"""CPU-only checks for mechanism configurations 6--8; no data or CUDA calls.

The real integrated trainer is AST-extracted, avoiding model/data imports.
Run in the training environment before any formal mechanism experiment:
python -B tests/test_mechanism10_pair_controls.py --code-root NEW_CODE \
    --reference-loss FROZEN_REFERENCE/utils/crsd_losses.py --output REPORT.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact(a, b, message):
    if not torch.equal(a, b):
        raise AssertionError(message)


def loss_grad(losses, s, t, times, events, **kwargs):
    student = s.detach().clone().requires_grad_(True)
    teacher = t.detach().clone().requires_grad_(True)
    state = torch.random.get_rng_state().clone()
    loss, stats = losses.pairwise_risk_distillation_loss(student, teacher, times, events, **kwargs)
    loss.backward()
    exact(state, torch.random.get_rng_state(), "pair objective consumed RNG")
    assert teacher.grad is None, "teacher risk must remain detached"
    assert torch.isfinite(loss) and torch.isfinite(student.grad).all()
    return loss.detach(), student.grad.detach(), stats


def mask_tests(losses):
    times = torch.tensor([1., 2., 2., 3.])
    events = torch.tensor([1, 1, 0, 0]).bool()
    mask, count = losses.build_comparable_pair_mask(times, events)
    expected = torch.tensor([[0, 1, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]).bool()
    exact(mask, expected, "ties/censored earlier observations must not be comparable")
    assert count == 4
    assert not mask.diagonal().any()
    exact(losses.censorship_to_event_indicator(torch.tensor([0, 1, 1, 0])),
          torch.tensor([1, 0, 0, 1]).bool(), "censorship convention")
    try:
        losses.censorship_to_event_indicator(torch.tensor([0, 2]))
    except ValueError:
        pass
    else:
        raise AssertionError("nonbinary censorship accepted")
    return {"strict_time_ties_excluded": True, "censored_earlier_not_ordered": True,
            "event_conversion_verified": True}


def target_tests(losses, reference):
    s = torch.tensor([.3, -.8, .9, -.2, 1.2, -.4, .5, .1])
    t = torch.tensor([1.6, .5, -.2, 2.0, -1.0, .8, .1, -.6])
    times = torch.tensor([1., 2., 2., 3., 4., 4., 5., 6.])
    events = torch.tensor([1, 1, 0, 1, 0, 1, 1, 0]).bool()
    mask, _ = losses.build_comparable_pair_mask(times, events)
    kwargs = dict(teacher_temperature=.7, student_temperature=1.3, confidence_gamma=2.,
                  min_pair_confidence=.1, pair_filter="correct")
    q = torch.sigmoid((t[:, None] - t[None, :]) / kwargs["teacher_temperature"])
    confidence = (2 * (q - .5).abs()).clamp(0., 1.)
    retained = mask & (q > .5) & (confidence >= kwargs["min_pair_confidence"])
    weights = confidence[retained].pow(kwargs["confidence_gamma"])
    soft = loss_grad(losses, s, t, times, events, **kwargs)
    hard = loss_grad(losses, s, t, times, events, target_mode="hard_teacher_matched", **kwargs)
    assert retained.any()
    assert soft[2] == hard[2], "soft/hard rule matching changed mask or diagnostic counts"
    for target, got in ((q[retained], soft), (torch.ones(int(retained.sum())), hard)):
        manual_s = s.clone().requires_grad_(True)
        z = (manual_s[:, None] - manual_s[None, :])[retained] / kwargs["student_temperature"]
        expected = (weights * F.binary_cross_entropy_with_logits(z, target, reduction="none")).sum() / weights.sum()
        expected.backward()
        exact(got[0], expected.detach(), "manual BCE value mismatch")
        exact(got[1], manual_s.grad, "manual BCE gradient mismatch")
    assert not torch.equal(soft[1], hard[1]), "softness fixture should change student gradient"

    all_hard = loss_grad(losses, s, t, times, events, target_mode="hard_all_comparable", **kwargs)
    manual_s = s.clone().requires_grad_(True)
    all_logits = (manual_s[:, None] - manual_s[None, :])[mask] / kwargs["student_temperature"]
    expected = F.binary_cross_entropy_with_logits(all_logits, torch.ones_like(all_logits), reduction="none").sum() / float(mask.sum())
    expected.backward()
    exact(all_hard[0], expected.detach(), "all-comparable hard objective must be unit-weight BCE")
    exact(all_hard[1], manual_s.grad, "all-comparable hard gradient mismatch")
    assert all_hard[2]["distilled_pair_count"] == float(mask.sum())
    teacher_independence_cases = 0
    for teacher in (t * -30, torch.zeros_like(t), t.flip(0), t * 100):
        for pair_filter in ("correct", "all"):
            changed = loss_grad(losses, s, teacher, times, events, target_mode="hard_all_comparable",
                                teacher_temperature=3., student_temperature=1.3,
                                confidence_gamma=5., min_pair_confidence=1., pair_filter=pair_filter)
            exact(all_hard[0], changed[0], "all-comparable value depends on teacher/filter/confidence")
            exact(all_hard[1], changed[1], "all-comparable gradient depends on teacher/filter/confidence")
            assert changed[2]["distilled_pair_count"] == float(mask.sum())
            teacher_independence_cases += 1

    empty_cases = 0
    for mode in ("teacher_soft", "hard_teacher_matched", "hard_all_comparable"):
        for empty_times, empty_events in ((times, torch.zeros_like(events)),
                                          (torch.ones_like(times), events),
                                          (times[:1], events[:1])):
            n = empty_times.numel()
            got = loss_grad(losses, s[:n], t[:n], empty_times, empty_events, target_mode=mode)
            exact(got[0], torch.tensor(0.), "empty pairs must produce differentiable zero")
            exact(got[1], torch.zeros(n), "empty pair gradient must be zero")
            assert got[2]["comparable_pair_count"] == 0
            empty_cases += 1
    for mode in ("teacher_soft", "hard_teacher_matched"):
        got = loss_grad(losses, s, torch.zeros_like(t), times, events, target_mode=mode)
        assert got[2]["comparable_pair_count"] > 0 and got[2]["distilled_pair_count"] == 0
        exact(got[0], torch.tensor(0.), "teacher-filter-empty loss must be zero")
        exact(got[1], torch.zeros_like(s), "teacher-filter-empty gradient must be zero")
        empty_cases += 1

    invalid_cases = 0
    for invalid in ({"target_mode": "all_comparable_hard"},
                    {"target_mode": "hard_teacher_matched", "pair_filter": "all"},
                    {"target_mode": "hard_all_comparable", "pair_filter": "censor_naive"},
                    {"target_mode": "hard_all_comparable", "student_temperature": 0.}):
        try:
            losses.pairwise_risk_distillation_loss(s, t, times, events, **invalid)
        except ValueError:
            invalid_cases += 1
        else:
            raise AssertionError(f"invalid control configuration accepted: {invalid}")

    regression_cases = 0
    if reference is not None:
        gen = torch.Generator().manual_seed(20261026)
        for i in range(48):
            n = (1, 2, 8, 12)[i % 4]
            sr, tr = torch.randn(n, generator=gen), torch.randn(n, generator=gen)
            tm = torch.randint(1, 6, (n,), generator=gen).float()
            ev = torch.randint(0, 2, (n,), generator=gen).bool()
            kw = dict(pair_filter=("correct", "all", "censor_naive")[i % 3],
                      confidence_gamma=(0., 1., 2.)[i % 3], min_pair_confidence=(0., .1, .99)[i % 3],
                      teacher_temperature=(.5, 1., 2.)[i % 3], student_temperature=(1., 2.)[i % 2])
            a, b = loss_grad(losses, sr, tr, tm, ev, **kw), loss_grad(reference, sr, tr, tm, ev, **kw)
            exact(a[0], b[0], "default soft value regression")
            exact(a[1], b[1], "default soft gradient regression")
            assert a[2] == b[2]
            regression_cases += 1
    return {"soft_hard_manual_values_and_gradients": True, "same_forward_rule_masks_match": True,
            "all_hard_unit_weight_manual_value_and_gradient": True,
            "all_hard_teacher_independence_cases": teacher_independence_cases,
            "empty_pair_cases": empty_cases, "invalid_configurations_rejected": invalid_cases,
            "default_soft_reference_regressions": regression_cases, "rng_and_teacher_detach": True}


def trainer_tests(losses, core_path):
    tree = ast.parse(core_path.read_text(encoding="utf-8"))
    names = {"_crsd_loss_modes", "_compute_crsd_global_loss"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == 2, "trainer must provide both actual CRSD core functions"
    calls = {"n": 0}
    def tracked_pair(*args, **kwargs):
        calls["n"] += 1
        return losses.pairwise_risk_distillation_loss(*args, **kwargs)
    scope = {"torch": torch, "pairwise_risk_distillation_loss": tracked_pair}
    for name in ("censorship_to_event_indicator", "representation_distillation_loss", "crsd_warmup_factor"):
        scope[name] = getattr(losses, name)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(core_path), "exec"), scope)
    def exercise(ablation, target, no_events, epoch=20):
        s = torch.tensor([.3, -.8, .9, -.2, 1.2, -.4, .5, .1]).reshape(-1, 1).requires_grad_(True)
        t = torch.tensor([1.6, .5, -.2, 2., -1., .8, .1, -.6]).reshape(-1, 1).requires_grad_(True)
        emb = torch.arange(32).reshape(8, 4).float().div(31).requires_grad_(True)
        temb = torch.arange(32).reshape(8, 4).float().flip(1).requires_grad_(True)
        args = SimpleNamespace(crsd_ablation_mode=ablation, crsd_pair_target_mode=target,
                               crsd_pair_lambda=.1, crsd_repr_lambda=.05,
                               crsd_student_temperature=1., crsd_teacher_temperature=1.,
                               crsd_start_epoch=5, crsd_ramp_epochs=10)
        before = calls["n"]
        total, stats = scope["_compute_crsd_global_loss"](
            s, t, emb, temb, torch.tensor([1., 2., 2., 3., 4., 4., 5., 6.]),
            torch.ones(8) if no_events else torch.tensor([0., 0., 1., 0., 1., 0., 0., 1.]),
            args, {}, epoch, lambda S, c, event_time: S.sum() * 0.)
        total.backward()
        assert t.grad is None and temb.grad is None
        if epoch >= 15:
            assert stats["crsd_repr_lambda_effective"] == .05 and stats["crsd_repr_loss"] > 0
            assert emb.grad is not None and float(emb.grad.abs().sum()) > 0
        if ablation == "repr_only":
            assert calls["n"] == before, "Pair-disabled model still evaluated pair loss"
            assert stats["crsd_pair_lambda_effective"] == 0.
            exact(s.grad, torch.zeros_like(s), "Pair-disabled synthetic Cox risk gradient must be zero")
        if no_events:
            assert stats["crsd_distilled_pair_count"] == 0 and stats["crsd_pair_loss"] == 0.
            exact(s.grad, torch.zeros_like(s), "No-event synthetic Cox/pair risk gradient must be zero")
        if epoch < 5:
            assert stats["crsd_pair_lambda_effective"] == stats["crsd_repr_lambda_effective"] == 0.
            exact(emb.grad, torch.zeros_like(emb), "pre-warmup repr effective gradient must be zero")
        return stats
    for target in ("teacher_soft", "hard_teacher_matched", "hard_all_comparable"):
        exercise("crsd_full", target, no_events=True)
        exercise("repr_only", target, no_events=False)
    soft = exercise("crsd_full", "teacher_soft", no_events=False)
    hard = exercise("crsd_full", "hard_teacher_matched", no_events=False)
    all_hard = exercise("crsd_full", "hard_all_comparable", no_events=False)
    assert soft["crsd_distilled_pair_count"] == hard["crsd_distilled_pair_count"]
    assert all_hard["crsd_distilled_pair_count"] == all_hard["crsd_comparable_pair_count"]
    exercise("crsd_full", "hard_teacher_matched", no_events=False, epoch=0)
    return {"actual_core_passthrough_all_three_modes": True, "repr_active_when_pair_empty": True,
            "repr_only_skips_pair_function": True, "pre_warmup_effective_coefficients_zero": True,
            "trainer_exercises": 10}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--core-source", type=Path)
    parser.add_argument("--reference-loss", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.code_root.resolve()
    loss_path = root / "utils/crsd_losses.py"
    core_path = args.core_source or root / "utils/core_funcs.py"
    losses = load_module("mechanism10_losses", loss_path)
    reference = load_module("mechanism10_reference_losses", args.reference_loss) if args.reference_loss else None
    report = {"status": "PASS", "device": "cpu", "torch_version": torch.__version__,
              "masks": mask_tests(losses), "targets": target_tests(losses, reference),
              "trainer": trainer_tests(losses, core_path), "sha256": {}}
    for path in (loss_path, core_path, Path(__file__).resolve()):
        report["sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.reference_loss:
        report["reference_loss_sha256"] = hashlib.sha256(args.reference_loss.read_bytes()).hexdigest()
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
