import copy
import os
import sys
import types
from argparse import Namespace

import numpy as np
import pytest
import torch
import torch.nn as nn


# The production V100 environment provides these dependencies.  Lightweight
# stubs let utility and model smoke tests run in a minimal local torch env.
if 'lifelines' not in sys.modules:
    lifelines = types.ModuleType('lifelines')
    lifelines_utils = types.ModuleType('lifelines.utils')
    lifelines_utils.concordance_index = lambda *args, **kwargs: 0.5
    lifelines.utils = lifelines_utils
    sys.modules.setdefault('lifelines', lifelines)
    sys.modules.setdefault('lifelines.utils', lifelines_utils)
if 'sksurv' not in sys.modules:
    sksurv = types.ModuleType('sksurv')
    sksurv_metrics = types.ModuleType('sksurv.metrics')
    sksurv_metrics.concordance_index_censored = lambda *args, **kwargs: (0.5,)
    sksurv.metrics = sksurv_metrics
    sys.modules.setdefault('sksurv', sksurv)
    sys.modules.setdefault('sksurv.metrics', sksurv_metrics)
if 'nystrom_attention' not in sys.modules:
    nystrom_attention = types.ModuleType('nystrom_attention')

    class NystromAttention(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x, *args, **kwargs):
            return x

    nystrom_attention.NystromAttention = NystromAttention
    sys.modules.setdefault('nystrom_attention', nystrom_attention)
if 'torch_geometric' not in sys.modules:
    torch_geometric = types.ModuleType('torch_geometric')
    torch_geometric_data = types.ModuleType('torch_geometric.data')

    class Data:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    torch_geometric_data.Data = Data
    torch_geometric_data.Dataset = torch.utils.data.Dataset
    torch_geometric.data = torch_geometric_data
    sys.modules.setdefault('torch_geometric', torch_geometric)
    sys.modules.setdefault('torch_geometric.data', torch_geometric_data)


from datasets_custom.crsd_view_sampler import CRSDViewConfig, CRSDViewSampler
from models.crsd_projector import CRSDProjector
from utils.crsd_losses import (
    build_comparable_pair_mask,
    censorship_to_event_indicator,
    pairwise_risk_distillation_loss,
    representation_distillation_loss,
)
from utils.ema_teacher import make_ema_teacher, update_ema_teacher
from utils.crsd_checkpoint import build_crsd_checkpoint, load_crsd_checkpoint


def _patches(n=20, d=4):
    features = torch.arange(n * d, dtype=torch.float32).reshape(n, d)
    coords = torch.stack([torch.arange(n), torch.arange(n) + 100], dim=1).int()
    return features, coords


def _sampler(**kwargs):
    config = dict(teacher_max_patches=12, student_ratio=0.5, min_student_patches=1,
                  sampling='subset', seed=7, fold=2)
    config.update(kwargs)
    return CRSDViewSampler(CRSDViewConfig(**config))


def test_two_views_subset_and_coordinate_alignment():
    x, coords = _patches()
    out = _sampler()(x, coords, 'case-a')
    assert set(out['student_indices'].tolist()).issubset(set(out['teacher_indices'].tolist()))
    assert torch.equal(out['teacher_features'], x[out['teacher_indices']])
    assert torch.equal(out['teacher_coords'], coords[out['teacher_indices']])
    assert torch.equal(out['student_features'], x[out['student_indices']])
    assert torch.equal(out['student_coords'], coords[out['student_indices']])


def test_patients_do_not_share_view_indices_by_seed_identity():
    x, coords = _patches(100)
    sampler = _sampler(teacher_max_patches=20)
    a = sampler(x, coords, 'patient-a')['teacher_indices']
    b = sampler(x, coords, 'patient-b')['teacher_indices']
    assert not torch.equal(a, b)


def test_view_reproducibility_and_epoch_change():
    x, coords = _patches(100)
    one = _sampler(teacher_max_patches=20)
    two = _sampler(teacher_max_patches=20)
    one.set_epoch(3); two.set_epoch(3)
    assert torch.equal(one(x, coords, 'p')['teacher_indices'], two(x, coords, 'p')['teacher_indices'])
    before = one(x, coords, 'p')['teacher_indices']
    one.set_epoch(4)
    after = one(x, coords, 'p')['teacher_indices']
    assert not torch.equal(before, after)


@pytest.mark.parametrize('n', [1, 2, 8])
def test_low_patch_counts_are_nonempty_without_duplication(n):
    x, coords = _patches(n)
    out = _sampler(min_student_patches=128)(x, coords, f'p-{n}')
    assert out['teacher_count'] == n
    assert 1 <= out['student_count'] <= n
    assert len(set(out['student_indices'].tolist())) == out['student_count']


def test_independent_sampling_is_valid():
    x, coords = _patches(100)
    out = _sampler(sampling='independent', teacher_max_patches=20)(x, coords, 'p')
    assert out['student_count'] <= out['teacher_count']
    assert out['student_indices'].min() >= 0 and out['student_indices'].max() < 100


def test_dataset_emits_dual_view_only_when_crsd_active():
    import pandas as pd
    import datasets_custom.dataset_patch as dataset_patch
    dataset_patch.args = Namespace(
        crsd_enable=True, crsd_ablation_mode='crsd_full',
        crsd_teacher_max_patches=12, crsd_student_ratio=.5,
        crsd_min_student_patches=1, crsd_view_sampling='subset',
        seed=1, current_fold=0,
    )
    frame = pd.DataFrame({'case_id': ['p'], 'censorship': [0], 'dataset': ['x']})
    split = dataset_patch.Generic_Split(frame, mode='train', use_transform=True, case_col='case_id')
    x, coords = _patches(20)
    split.in_memory = True
    split.data_in_memory = [(x, coords, 10, 0, 'p')]
    sample = split[0]
    assert len(sample) == 9 and sample[0].shape[0] == 12 and sample[2].shape[0] == 6


def test_censorship_mapping_repository_semantics():
    assert torch.equal(
        censorship_to_event_indicator(torch.tensor([0, 1, 1, 0])),
        torch.tensor([True, False, False, True]),
    )


def test_comparable_pair_mask_censoring_and_ties():
    # event at 2 is comparable to later censor at 5 and event at 8.  The
    # censor at 1 establishes no ordering; tied time 2 is excluded.
    times = torch.tensor([2., 5., 1., 2., 8.])
    events = torch.tensor([1, 0, 0, 1, 1])
    mask, count = build_comparable_pair_mask(times, events)
    expected = torch.zeros(5, 5, dtype=torch.bool)
    expected[0, 1] = expected[0, 4] = True
    expected[3, 1] = expected[3, 4] = True
    assert torch.equal(mask, expected)
    assert count == 4


def test_two_censored_patients_have_no_pair():
    mask, count = build_comparable_pair_mask(torch.tensor([1., 2.]), torch.tensor([0, 0]))
    assert count == 0 and not mask.any()


def test_pair_loss_no_pairs_is_safe_zero():
    s = torch.tensor([0.1, 0.2], requires_grad=True)
    loss, stats = pairwise_risk_distillation_loss(
        s, torch.tensor([0.2, 0.3]), torch.tensor([1., 2.]), torch.tensor([0, 0])
    )
    assert loss.item() == 0 and torch.isfinite(loss)
    loss.backward()
    assert s.grad is not None
    assert stats['distilled_pair_count'] == 0


def test_teacher_wrong_order_is_filtered():
    loss, stats = pairwise_risk_distillation_loss(
        torch.tensor([1., 0.], requires_grad=True), torch.tensor([0., 1.]),
        torch.tensor([1., 2.]), torch.tensor([1, 0]), pair_filter='correct',
        min_pair_confidence=0.0,
    )
    assert loss.item() == 0
    assert stats['comparable_pair_count'] == 1
    assert stats['teacher_correct_pair_count'] == 0


@pytest.mark.parametrize('pair_filter', ['correct', 'all'])
def test_pair_loss_finite_and_confidence_bounded(pair_filter):
    s = torch.tensor([0.2, -0.1, 0.4], requires_grad=True)
    loss, stats = pairwise_risk_distillation_loss(
        s, torch.tensor([2., 0., 1.]), torch.tensor([1., 3., 5.]),
        torch.tensor([1, 0, 1]), pair_filter=pair_filter, min_pair_confidence=0.0,
    )
    assert torch.isfinite(loss)
    assert 0 <= stats['teacher_confidence_mean'] <= 1
    loss.backward()
    assert torch.isfinite(s.grad).all()


@pytest.mark.parametrize('use_projector', [False, True])
def test_representation_loss_finite_and_backward(use_projector):
    student = torch.randn(4, 8, requires_grad=True)
    teacher = torch.randn(4, 8, requires_grad=True)
    sp = CRSDProjector(8, 6, 3) if use_projector else None
    tp = make_ema_teacher(sp) if use_projector else None
    loss, stats = representation_distillation_loss(student, teacher, sp, tp)
    assert torch.isfinite(loss) and -1 <= stats['repr_cosine_mean'] <= 1
    loss.backward()
    assert student.grad is not None
    assert teacher.grad is None


def test_projector_shape():
    assert CRSDProjector(16, 7, 5)(torch.randn(3, 16)).shape == (3, 5)


def test_teacher_frozen_and_excluded_from_optimizer():
    student = nn.Linear(4, 2)
    teacher = make_ema_teacher(student)
    optimizer = torch.optim.Adam(student.parameters())
    assert all(not p.requires_grad for p in teacher.parameters())
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
    assert not any(id(p) in optimizer_ids for p in teacher.parameters())


def test_ema_parameter_and_nonfloating_buffer_update():
    class Buffered(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([1.]))
            self.register_buffer('running', torch.tensor([2.]))
            self.register_buffer('counter', torch.tensor([1], dtype=torch.long))

    student = Buffered(); teacher = make_ema_teacher(student)
    student.weight.data.fill_(3); student.running.fill_(4); student.counter.fill_(9)
    decay = update_ema_teacher(teacher, student, 0.5, global_step=10, schedule='constant')
    assert decay == 0.5
    assert teacher.weight.item() == 2 and teacher.running.item() == 3
    assert teacher.counter.item() == 9


def test_teacher_forward_has_no_grad_graph():
    teacher = make_ema_teacher(nn.Linear(4, 2))
    with torch.no_grad():
        out = teacher(torch.randn(3, 4))
    assert out.grad_fn is None


@pytest.mark.parametrize('mode,use_pair,use_repr', [
    ('pair_only', True, False), ('repr_only', False, True), ('crsd_full', True, True),
])
def test_ablation_modes(mode, use_pair, use_repr):
    assert (mode in {'pair_only', 'crsd_full'}) is use_pair
    assert (mode in {'repr_only', 'crsd_full'}) is use_repr


@pytest.mark.parametrize('mode', ['pair_only', 'repr_only', 'crsd_full', 'full_all_pairs'])
def test_ablation_modes_execute_real_loss(mode):
    from utils.core_funcs import _compute_crsd_global_loss
    from utils.utils_loss import CoxPHLoss
    args = Namespace(
        crsd_ablation_mode=mode, crsd_pair_filter='correct',
        crsd_teacher_temperature=1., crsd_student_temperature=1.,
        crsd_confidence_gamma=1., crsd_min_pair_confidence=0.,
        crsd_start_epoch=0, crsd_ramp_epochs=0,
        crsd_pair_lambda=.1, crsd_repr_lambda=.05,
    )
    student_risk = torch.tensor([[1.], [.2], [-.3]], requires_grad=True)
    teacher_risk = torch.tensor([[2.], [1.], [0.]])
    student_embedding = torch.randn(3, 4, requires_grad=True)
    teacher_embedding = torch.randn(3, 4)
    loss, stats = _compute_crsd_global_loss(
        student_risk, teacher_risk, student_embedding, teacher_embedding,
        torch.tensor([1., 2., 3.]), torch.tensor([0, 1, 0]), args,
        {'student_projector': None, 'teacher_projector': None}, 1, CoxPHLoss(alpha=0),
    )
    assert torch.isfinite(loss)
    assert (stats['crsd_pair_lambda_effective'] > 0) == (mode != 'repr_only')
    assert (stats['crsd_repr_lambda_effective'] > 0) == (mode != 'pair_only')
    loss.backward()
    assert student_risk.grad is not None


def test_baseline_ablation_disables_crsd_path():
    from utils.core_funcs import crsd_is_active
    assert not crsd_is_active(Namespace(crsd_enable=True, crsd_ablation_mode='baseline'))
    assert crsd_is_active(Namespace(crsd_enable=True, crsd_ablation_mode='crsd_full'))


def _actual_model(tmp_path, rtig=False):
    from models.models_demo.model_transmil_pamoe import transmil_pmoe
    prototype = tmp_path / ('proto_rtig.pt' if rtig else 'proto_mlp.pt')
    torch.save(torch.randn(4, 1024), prototype)
    return transmil_pmoe(
        n_classes=1, capacity_factor=2.0, num_expert_proto=4, num_expert_extra=2,
        prototype_pth=str(prototype), expert_type_proto='mlp', expert_type_extra='mlp',
        use_expert_interaction_graph=rtig,
    )


@pytest.mark.parametrize('rtig', [False, True])
def test_actual_pamoe_variants_crsd_forward_backward(tmp_path, rtig):
    model = _actual_model(tmp_path, rtig=rtig)
    output = model(torch.randn(2, 12, 1024), coords=torch.randint(0, 100, (2, 12, 2)),
                   return_slide_embedding=True)
    assert output['risk'].shape == (2, 1)
    assert output['slide_embedding'].shape == (2, 512)
    loss = output['risk'].float().mean() + output['slide_embedding'].float().square().mean()
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_legacy_forward_format_is_unchanged(tmp_path):
    model = _actual_model(tmp_path, rtig=False).eval()
    x = torch.randn(2, 8, 1024)
    legacy = model(x)
    assert isinstance(legacy, tuple) and len(legacy) == 4
    assert legacy[1].shape == (2, 1)


def _checkpoint_args():
    values = {
        'crsd_ablation_mode': 'crsd_full', 'crsd_teacher_max_patches': 4096,
        'crsd_student_ratio': 0.75, 'crsd_min_student_patches': 128,
        'crsd_view_sampling': 'subset', 'crsd_ema_decay': 0.995,
        'crsd_ema_schedule': 'warm', 'crsd_teacher_temperature': 1.0,
        'crsd_student_temperature': 1.0, 'crsd_pair_filter': 'correct',
        'crsd_min_pair_confidence': 0.1, 'crsd_confidence_gamma': 1.0,
        'crsd_pair_lambda': 0.1, 'crsd_repr_lambda': 0.05, 'crsd_start_epoch': 5,
        'crsd_ramp_epochs': 10, 'crsd_use_projector': True,
        'crsd_projector_hidden_dim': 6, 'crsd_projector_dim': 3,
        'seed': 1, 'model_type': 'pamoe_mlp',
    }
    return Namespace(**values)


def test_checkpoint_roundtrip_restores_teacher_prediction(tmp_path):
    args = _checkpoint_args()
    student = nn.Linear(4, 2); teacher = make_ema_teacher(student)
    sp = CRSDProjector(2, 6, 3); tp = make_ema_teacher(sp)
    optimizer = torch.optim.Adam(list(student.parameters()) + list(sp.parameters()))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    components = {'global_step': 7, 'ema_decay_current': 0.9}
    probe = torch.randn(3, 4)
    expected = teacher(probe).detach().clone()
    checkpoint = build_crsd_checkpoint(
        student, teacher, sp, tp, optimizer, scheduler, scaler, components, args, 4, 0
    )
    path = tmp_path / 'crsd.pt'; torch.save(checkpoint, path)
    for p in teacher.parameters(): p.data.add_(10)
    restored_components = {}
    start = load_crsd_checkpoint(
        path, student, teacher, sp, tp, optimizer, scheduler, scaler,
        restored_components, args, 0,
    )
    assert start == 5 and restored_components['global_step'] == 7
    assert torch.allclose(teacher(probe), expected)


def test_legacy_checkpoint_initializes_teacher_from_student(tmp_path):
    args = _checkpoint_args()
    student = nn.Linear(4, 2); teacher = make_ema_teacher(student)
    optimizer = torch.optim.Adam(student.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    expected = copy.deepcopy(student.state_dict())
    path = tmp_path / 'legacy.pt'; torch.save(expected, path)
    for p in teacher.parameters(): p.data.zero_()
    start = load_crsd_checkpoint(
        path, student, teacher, None, None, optimizer, scheduler, scaler, {}, args, 0,
    )
    assert start == 1
    for key, value in expected.items():
        assert torch.equal(teacher.state_dict()[key], value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='virtual4 replay requires CUDA')
@pytest.mark.parametrize('use_amp', [False, True])
def test_virtual4_global_batch_and_amp_step(use_amp):
    from utils.core_funcs import _crsd_virtual_dp_replay_train_step
    from utils.utils import NativeScalerWithGradNormCount
    from utils.utils_loss import CoxPHLoss

    class TinySurvival(nn.Module):
        slide_embedding_dim = 4

        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(4, 4)
            self.head = nn.Linear(4, 1)

        def forward(self, x, coords=None, return_slide_embedding=False):
            h = self.embed(x.mean(dim=1))
            risk = self.head(h)
            if return_slide_embedding:
                return {'risk': risk, 'slide_embedding': h,
                        'aux': {'loss_pamoe': None, 'loss_router_reg': None, 'graph_aux': None}}
            return None, risk, None, None

    student = TinySurvival().cuda(); teacher = make_ema_teacher(student).cuda()
    projector = CRSDProjector(4, 6, 3).cuda(); teacher_projector = make_ema_teacher(projector).cuda()
    optimizer = torch.optim.Adam(list(student.parameters()) + list(projector.parameters()), lr=1e-3)
    scaler = NativeScalerWithGradNormCount()
    args = Namespace(
        virtual_dp_chunks=4, virtual_dp_preserve_rng=True, virtual_dp_verify_replay=True,
        virtual_dp_replay_tolerance=1e-5, crsd_ablation_mode='crsd_full',
        crsd_teacher_temperature=1., crsd_student_temperature=1., crsd_pair_filter='correct',
        crsd_confidence_gamma=1., crsd_min_pair_confidence=0., crsd_start_epoch=0,
        crsd_ramp_epochs=0, crsd_pair_lambda=.1, crsd_repr_lambda=.05,
        crsd_ema_decay=.995, crsd_ema_schedule='warm', alpha_pamoe=0., grad_clip=None,
    )
    components = {'teacher_model': teacher, 'student_projector': projector,
                  'teacher_projector': teacher_projector, 'global_step': 0}
    teacher_x = [torch.randn(8, 4) for _ in range(8)]
    student_x = [item[:6].clone() for item in teacher_x]
    teacher_coords = [torch.arange(16).reshape(8, 2).int() for _ in range(8)]
    student_coords = [item[:6].clone() for item in teacher_coords]
    teacher_idx = [torch.arange(8) for _ in range(8)]
    student_idx = [torch.arange(6) for _ in range(8)]
    datas = [teacher_x, teacher_coords, student_x, student_coords,
             list(range(1, 9)), [0, 1, 0, 1, 0, 1, 0, 1],
             [f'p{i}' for i in range(8)], teacher_idx, student_idx]
    loss, risk, _, stats = _crsd_virtual_dp_replay_train_step(
        student, datas, args, CoxPHLoss(alpha=0), optimizer, scaler,
        components, epoch=10, use_fp16=use_amp,
    )
    assert torch.isfinite(loss) and risk.shape == (8, 1)
    assert stats['crsd_global_batch_size'] == 8
    assert stats['crsd_comparable_pair_count'] > 0
