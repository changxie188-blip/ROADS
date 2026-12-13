"""CPU-only checks for corrected Cox; exits nonzero on any required failure.

Examples:
  python test_cox_breslow.py --reference-only
  python test_cox_breslow.py --require-torch --original /path/to/old/utils_loss.py

Without torch the report explicitly says SKIPPED, never torch-tested. Scalar
reference checks use only the standard library and do not import the module.
"""
import argparse
import ast
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random
import sys


def logsumexp(values):
    pivot = max(values)
    return pivot + math.log(sum(math.exp(x - pivot) for x in values))


def reference(r, t, c):
    event_indices = [i for i, ci in enumerate(c) if ci == 0]
    if not event_indices:
        return 0.0
    return sum(logsumexp([r[j] for j in range(len(r)) if t[j] >= t[i]]) - r[i]
               for i in event_indices) / len(event_indices)


def reference_gradient(r, t, c):
    event_indices = [i for i, ci in enumerate(c) if ci == 0]
    grad = [0.0] * len(r)
    if not event_indices:
        return grad
    for i in event_indices:
        risk_set = [j for j in range(len(r)) if t[j] >= t[i]]
        log_den = logsumexp([r[j] for j in risk_set])
        for j in risk_set:
            grad[j] += math.exp(r[j] - log_den) / len(event_indices)
        grad[i] -= 1.0 / len(event_indices)
    return grad


def scalar_sorted_implementation(r, t, c):
    """Independent scalar transcription of the deployed sorted-group algorithm."""
    order = sorted(range(len(r)), key=lambda i: t[i], reverse=True)
    if not order or all(c[i] == 1 for i in order):
        return 0.0
    log_cumsum = []
    for i in order:
        log_cumsum.append(r[i] if not log_cumsum else logsumexp([log_cumsum[-1], r[i]]))
    terms = []
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and t[order[end + 1]] == t[order[start]]:
            end += 1
        for pos in range(start, end + 1):
            if c[order[pos]] == 0:
                terms.append(log_cumsum[end] - r[order[pos]])
        start = end + 1
    return sum(terms) / len(terms)


def close(a, b, tol=1e-10):
    assert math.isfinite(a) and math.isfinite(b), (a, b)
    assert abs(a - b) <= tol, (a, b, tol)


def scalar_checks():
    checks = []
    r = [math.log(2), math.log(3), math.log(5)]
    t, c = [1, 1, 2], [0, 1, 0]
    close(reference(r, t, c), math.log(5) / 2)
    close(scalar_sorted_implementation(r, t, c), math.log(5) / 2)
    checks.append("hand_calculation_tied_event_censor_riskset")
    close(reference(r, t, [0, 0, 0]), (math.log(5) + math.log(10 / 3)) / 3)
    checks.append("hand_calculation_multiple_tied_events_breslow")
    for perm in itertools.permutations(range(3)):
        close(scalar_sorted_implementation([r[i] for i in perm], [t[i] for i in perm],
                                           [c[i] for i in perm]), reference(r, t, c))
    checks.append("all_permutations_tied_case")
    assert scalar_sorted_implementation([10000., -10000.], [1, 1], [1, 1]) == 0
    close(scalar_sorted_implementation([], [], []), 0.)
    checks.append("event_free_and_empty_zero")
    for rr, tt, cc in [([10000., -10000., 0.], [1, 2, 1], [0, 0, 0]),
                       ([-10000., -10001., -9999.], [1, 1, 1], [0, 1, 0])]:
        close(scalar_sorted_implementation(rr, tt, cc), reference(rr, tt, cc), 1e-9)
    checks.append("extreme_logrisk_no_exp_overflow")
    rng = random.Random(20261025)
    max_diff = 0.
    max_gradient_error = 0.
    for _ in range(200):
        rr = [rng.uniform(-4., 4.) for _ in range(8)]
        tt = [rng.randrange(1, 5) for _ in range(8)]
        cc = [rng.randrange(2) for _ in range(8)]
        cc[0] = 0
        a, b = scalar_sorted_implementation(rr, tt, cc), reference(rr, tt, cc)
        max_diff = max(max_diff, abs(a - b))
        close(a, b)
        analytic = reference_gradient(rr, tt, cc)
        for k in range(8):
            plus, minus = rr[:], rr[:]
            plus[k] += 1e-5
            minus[k] -= 1e-5
            numeric = (scalar_sorted_implementation(plus, tt, cc)
                       - scalar_sorted_implementation(minus, tt, cc)) / 2e-5
            max_gradient_error = max(max_gradient_error, abs(analytic[k] - numeric))
            close(analytic[k], numeric, 2e-9)
        close(scalar_sorted_implementation([x + 1000 for x in rr], tt, cc), a, 1e-9)
    checks.extend(["200_random_exact_riskset_cases", "1600_scalar_finite_difference_gradients",
                   "constant_risk_shift_invariance"])
    return {"status": "PASS", "checks": checks, "random_cases": 200,
            "max_value_error": max_diff, "max_scalar_gradient_error": max_gradient_error,
            "note": "Scalar reference tests are NOT PyTorch autograd/gradcheck execution."}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def torch_checks(module_path, original_path):
    import torch
    module = load_module(module_path, "corrected_cox_module")
    loss_fn = module.CoxPHLoss(alpha=0)
    checks = []
    def evaluate(r, t, c, grad=False):
        rr = torch.tensor(r, dtype=torch.float64, requires_grad=grad)
        tt = torch.tensor(t, dtype=torch.float64)
        cc = torch.tensor(c, dtype=torch.float64)
        out = loss_fn(S=rr, c=cc, event_time=tt)
        assert out.device.type == "cpu"
        return out, rr, tt, cc

    r = [math.log(2), math.log(3), math.log(5)]
    t, c = [1, 1, 2], [0, 1, 0]
    out, rr, tt, cc = evaluate(r, t, c, True)
    close(out.item(), math.log(5) / 2)
    out.backward()
    for actual, expected in zip(rr.grad.tolist(), reference_gradient(r, t, c)):
        close(actual, expected)
    checks.append("hand_value_and_analytic_gradient")

    rng = random.Random(20261025)
    max_value_error, max_grad_error = 0., 0.
    for _ in range(100):
        r = [rng.uniform(-4., 4.) for _ in range(8)]
        t = [rng.randrange(1, 5) for _ in range(8)]
        c = [rng.randrange(2) for _ in range(8)]
        c[0] = 0
        out, rr, tt, cc = evaluate(r, t, c, True)
        expected_value = reference(r, t, c)
        max_value_error = max(max_value_error, abs(out.item() - expected_value))
        close(out.item(), expected_value)
        out.backward()
        for actual, expected in zip(rr.grad.tolist(), reference_gradient(r, t, c)):
            max_grad_error = max(max_grad_error, abs(actual - expected))
            close(actual, expected)
    checks.append("100_random_values_and_autograd_vs_exact_risksets")

    r = torch.tensor([.2, -.4, .8, 1.2, -.7], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([2., 1., 2., 3., 1.], dtype=torch.float64)
    c = torch.tensor([0., 0., 1., 0., 1.], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda risk: loss_fn(risk, c, t), (r,),
                                    eps=1e-6, atol=1e-6, rtol=1e-5)
    checks.append("torch_autograd_gradcheck_ties")
    expected_loss = loss_fn(r, c, t)
    expected_grad = torch.autograd.grad(expected_loss, r)[0]
    for perm_tuple in itertools.permutations(range(5)):
        perm = torch.tensor(perm_tuple)
        rp = r.detach()[perm].clone().requires_grad_()
        actual_loss = loss_fn(rp, c[perm], t[perm])
        actual_grad = torch.autograd.grad(actual_loss, rp)[0]
        assert torch.allclose(expected_loss, actual_loss, atol=1e-12, rtol=0.)
        assert torch.allclose(expected_grad[perm], actual_grad, atol=1e-12, rtol=0.)
    checks.append("120_full_permutations_loss_and_patient_gradients")

    for r, t, c in [([10000., -10000., 0.], [1, 2, 1], [0, 0, 0]),
                    ([-10000., -10001., -9999.], [1, 1, 1], [0, 1, 0])]:
        out, rr, tt, cc = evaluate(r, t, c, True)
        close(out.item(), reference(r, t, c), 1e-9)
        out.backward()
        assert bool(torch.isfinite(rr.grad).all())
    checks.append("extreme_logrisk_finite_value_and_grad")

    for risks in [[.2, -.8, 2.], []]:
        out, rr, tt, cc = evaluate(risks, [1.] * len(risks), [1.] * len(risks), True)
        assert out.item() == 0. and out.requires_grad
        out.backward()
        assert torch.equal(rr.grad, torch.zeros_like(rr))
    # Even when the supervised Cox term is zero, another auxiliary branch works.
    out, rr, tt, cc = evaluate([.2, -.8, 2.], [1, 2, 3], [1, 1, 1], True)
    (out + rr.square().mean()).backward()
    assert bool((rr.grad.abs() > 0).all())
    checks.append("event_free_empty_differentiable_zero_auxiliary_continues")

    # Without ties, difference from old epsilon-stabilized loss is only its
    # explicit epsilon perturbation; exact no-epsilon cumulative math agrees.
    r, t, c = [.2, -.4, .8, 1.2, -.7], [1., 4., 2., 5., 3.], [0., 1., 0., 0., 1.]
    out, rr, tt, cc = evaluate(r, t, c)
    legacy = module.LegacyCoxPHLoss(alpha=0).cox_ph_loss(rr, tt, cc, eps=0.)
    close(out.item(), legacy.item(), 1e-12)
    legacy_default = module.LegacyCoxPHLoss(alpha=0)(rr, cc, tt)
    close(out.item(), legacy_default.item(), 2e-6)
    checks.append("untied_legacy_equivalence_with_explicit_epsilon_tolerance")

    rr32 = torch.tensor([10000., -10000., 0.], requires_grad=True)
    l32 = loss_fn(rr32, torch.tensor([0., 0., 0.]), torch.tensor([1., 2., 1.]))
    l32.backward()
    assert torch.isfinite(l32) and bool(torch.isfinite(rr32.grad).all())
    checks.append("float32_extreme_stability")

    try:
        module.CoxPHLoss(alpha=.1)
        raise AssertionError("Nonzero alpha should not silently produce a Cox objective")
    except ValueError:
        pass
    try:
        loss_fn.cox_ph_loss_sorted(torch.tensor([1.]), torch.tensor([0.]))
        raise AssertionError("Cannot infer ties without duration")
    except ValueError:
        pass
    for r, t, c in [([1., 2.], [1.], [0., 1.]), ([1.], [1.], [.5]),
                    ([float("nan")], [1.], [0.])]:
        try:
            evaluate(r, t, c)
            raise AssertionError("Invalid input must fail")
        except ValueError:
            pass
    checks.append("invalid_alpha_missing_duration_shapes_censor_nan_rejected")

    optional_regression = "NOT_REQUESTED"
    if original_path:
        old = load_module(original_path, "original_cox_module")
        hazards = torch.tensor([[.1, .2, .3], [.3, .4, .2], [.2, .3, .1]], dtype=torch.float64)
        S = torch.cumprod(1 - hazards, dim=1)
        Y = torch.tensor([0, 1, 2])
        censor = torch.tensor([0, 1, 0])
        for name in ("nll_loss", "ce_loss"):
            for alpha in (0., .15, .4):
                assert torch.equal(getattr(module, name)(hazards, S, Y, censor, alpha=alpha),
                                   getattr(old, name)(hazards, S, Y, censor, alpha=alpha))
        for name in ("CrossEntropySurvLoss", "NLLSurvLoss"):
            assert torch.equal(getattr(module, name)()(hazards, S, Y, censor),
                               getattr(old, name)()(hazards, S, Y, censor))
        checks.append("optional_ce_nll_losses_bit_exact_vs_original")
        optional_regression = "PASS"
    return {"status": "PASS", "torch_version": torch.__version__, "device": "cpu",
            "checks": checks, "max_random_value_error": max_value_error,
            "max_random_autograd_error": max_grad_error,
            "optional_original_file_regression": optional_regression}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--require-torch", action="store_true")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--module", type=Path, default=Path(__file__).with_name("utils_loss.py"))
    args = parser.parse_args()
    ast.parse(args.module.read_text(encoding="utf-8"))
    report = {"implementation_version": "breslow_eventnorm_logcumsumexp_v1_20261025",
              "patched_sha256": hashlib.sha256(args.module.read_bytes()).hexdigest(),
              "syntax": "PASS", "scalar_reference": scalar_checks()}
    if args.original:
        report["original_sha256"] = hashlib.sha256(args.original.read_bytes()).hexdigest()
    if args.reference_only:
        report["torch"] = {"status": "SKIPPED", "reason": "reference-only explicitly requested"}
    elif importlib.util.find_spec("torch") is None:
        report["torch"] = {"status": "SKIPPED", "reason": "torch is not installed locally"}
    else:
        report["torch"] = torch_checks(args.module, args.original)
    report["status"] = ("PASS" if report["torch"]["status"] == "PASS" else "REFERENCE_ONLY_PASS")
    print(json.dumps(report, indent=2))
    if args.require_torch and report["torch"]["status"] != "PASS":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
