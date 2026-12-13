"""Patch budget checks, event sampling and optional run diagnostics."""
from pathlib import Path
from argparse import Namespace
import argparse
import ast
import csv
import hashlib
import json
import math
import os
import pickle
import random
import subprocess
import sys

PROTOCOL = 'prefix20000_v1'
CAP = 20000
COX_SHA = '4e450b71d33bfc533ea3ff86f7b31c0369726bbd28f93642f8f5edde26d5b707'
UUIDS = {v.strip() for v in os.environ.get('ROADS_GPU_UUIDS', '').split(',') if v.strip()}
DATASETS = ('LGG', 'BRCA', 'PAAD', 'OV', 'HNSC')
PROJECT_ROOT = Path(os.environ.get('ROADS_PROJECT_ROOT', Path(__file__).resolve().parent)).resolve()
RUN_ROOT = Path(os.environ.get('ROADS_RUN_ROOT', PROJECT_ROOT / 'runs')).resolve()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def protocol(args):
    require(getattr(args, 'patch_budget_protocol', None) == PROTOCOL, 'Wrong registered patch budget protocol')
    require(getattr(args, 'fullbag_input', None) is False, 'This run is capped, not full-bag')
    require(all(int(getattr(args, k)) == CAP for k in ('max_patch_num', 'max_patch_num_eval', 'crsd_teacher_max_patches')),
            'All three patch caps must be exactly 20000')


class IsolatedEventSampler:
    """Same inherited event-aware sampler, isolated from model/augmentation RNG.

    Materialize before yielding so feature noise cannot consume the private RNG.
    The old sampler's __len__ counts batches, not yielded indices; fix that here.
    """
    def __init__(self, base_sampler, seed, fold):
        self.base = base_sampler
        self.seed, self.fold, self.epoch = int(seed), int(fold), 0
        self.cached = None

    def set_epoch(self, epoch):
        epoch = int(epoch)
        if self.epoch != epoch:
            self.epoch, self.cached = epoch, None

    def _indices(self):
        if self.cached is None:
            import numpy as np
            state_py, state_np = random.getstate(), np.random.get_state()
            # Historical salt is retained byte-for-byte. Its text does not
            # select a cohort; actual inner-training membership does.
            payload = f'lgg_cap20000_sampler_v1|{self.seed}|{self.fold}|{self.epoch}'.encode()
            seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], 'little')
            try:
                random.seed(seed)
                np.random.seed(seed)
                indices = list(iter(self.base))
            finally:
                random.setstate(state_py)
                np.random.set_state(state_np)
            require(len(indices) % 8 == 0 and len(indices) == len(set(indices)), 'Inherited sampler lost/duplicated original batch8')
            self.cached = tuple(map(int, indices))
        return self.cached

    def __iter__(self):
        return iter(self._indices())

    def __len__(self):
        return len(self._indices())


def record_raw(args, case_id, x, coords, dataset_mode):
    import torch
    protocol(args)
    n = int(x.shape[0])
    require(x.ndim == 2 and x.shape[1] == 1024 and n > 0, 'Invalid raw N x 1024 input')
    require(coords.shape == (n, 2) and bool(torch.isfinite(x).all()) and bool((coords >= 0).all()), 'Invalid raw features/coordinates')
    key = str(case_id)
    cache = getattr(args, '_budget_raw', {})
    if key in cache:
        require(cache[key]['n'] == n, 'Raw source patch count changed')
    cache[key] = dict(n=n, phase=str(dataset_mode))
    args._budget_raw = cache


def record_inputs(args, cases, counts, phase=None, teacher_counts=None, padded_count=None, teacher_padded_count=None):
    protocol(args)
    ids, used = list(map(str, cases)), list(map(int, counts))
    cache = getattr(args, '_budget_raw', {})
    require(len(ids) == len(used) == len(set(ids)), 'Missing/duplicate patients in actual model input')
    require(all(key in cache for key in ids), 'Input missing independent raw-reader evidence')
    phases = {cache[key]['phase'] for key in ids}
    phase = str(phase) if phase is not None else next(iter(phases))
    require(phases == {phase} and phase in {'train', 'val', 'test'}, 'Input role changed')
    raw = [cache[key]['n'] for key in ids]
    parent = [min(n, CAP) for n in raw]
    teachers = None if teacher_counts is None else list(map(int, teacher_counts))
    expected = parent
    if teachers is not None:
        require(phase == 'train' and teachers == parent, 'Teacher must use exactly the capped prefix')
        expected = [min(n, max(int(args.crsd_min_student_patches), math.ceil(n * float(args.crsd_student_ratio)))) for n in parent]
    require(used == expected, 'Actual forward patch budget mismatch; no silent truncation/drop')
    if padded_count is not None:
        require(max(used) <= padded_count <= CAP, 'Invalid padded model token axis')
    if teacher_padded_count is not None:
        require(teachers is not None and max(teachers) <= teacher_padded_count <= CAP, 'Invalid padded teacher token axis')
    if phase == 'train':
        require(len(ids) == 8, 'Original global Cox risk set must contain eight distinct patients')
    fold = int(args.current_fold)
    counters = getattr(args, '_budget_counters', {})
    counter_key = (fold, phase)
    counters[counter_key] = counters.get(counter_key, 0) + 1
    args._budget_counters = counters
    directory = os.environ.get('FULLBAG_DIAGNOSTICS_DIR')
    if directory:
        path = Path(directory) / f'fold_{fold}.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        item = dict(protocol=PROTOCOL, phase=phase, fold=fold, phase_step=counters[counter_key],
                    case_ids=ids, raw_counts=raw, capped_parent_counts=parent, used_counts=used,
                    teacher_counts=teachers, actual_batch_size=len(ids), all_expected_patches_used=True,
                    padded_model_token_axis=padded_count, padded_teacher_token_axis=teacher_padded_count,
                    count_semantics='valid real patches; inherited batch padding is separately recorded')
        with path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(item, allow_nan=False) + '\n')


def record_terminal(args, epoch):
    protocol(args)
    step = int(args._review3_global_step)
    require(step > 0, 'No original training batches before terminal marker')
    destination = Path(args.results_dir) / f's_{args.current_fold}_terminal_metadata.json'
    require(not destination.exists(), 'Preserve prior terminal evidence before any technical retry')
    dump(destination, dict(fold=int(args.current_fold), finished_epoch=int(epoch), last_global_step=step,
                           protocol=PROTOCOL, formal_or_smoke='smoke' if getattr(args, 'review3_smoke', False) else 'formal',
                           source='independent training-loop counter after last optimizer batch, before final inference'))


def initialize(project, root, config_path=None, dataset=None):
    project, root = Path(project).resolve(), Path(root).resolve()
    require(project == PROJECT_ROOT, 'Unauthorized project')
    require(root == RUN_ROOT, 'Unauthorized run root')
    require(dataset in DATASETS, 'One registered remaining cohort is required')
    os.chdir(project)
    sys.path.insert(0, str(project))
    sys.path.insert(1, str(root))
    require(sha(project / 'utils/utils_loss.py') == COX_SHA, 'Original Cox source changed')
    if config_path is None:
        candidates = [j for j in read(root / 'experiment_manifest.json') if j['dataset'] == dataset]
        require(candidates, 'No registered config for selected cohort')
        config_path = candidates[0]['config']
    import yaml
    cfg = yaml.safe_load(Path(config_path).read_text())
    require(cfg.get('fullbag_dataset') == dataset, 'Config/cohort mismatch')
    from utils.utils import get_args
    args = get_args(Namespace(task='survival', project_name=dataset, yml_opt_path=str(config_path)))
    args.fullbag_dataset = dataset
    protocol(args)
    return project, root, args


def metadata_manifest(args):
    import h5py
    from datasets_custom.make_datasets_utils import get_dataset_total, get_dataset_splits
    all_data = get_dataset_total(args)
    reuse_path = RUN_ROOT / 'private_data_reuse_audit.json'
    reuse = read(reuse_path)
    require(args.fullbag_dataset in reuse, 'Missing frozen role-reuse audit for cohort')
    frozen_folds = reuse[args.fullbag_dataset]['folds']
    records, folds, outer = {}, [], []
    for fold in range(5):
        args.current_fold = fold
        frozen = (frozen_folds[str(fold)] if str(fold) in frozen_folds else frozen_folds[fold]) \
            if isinstance(frozen_folds, dict) else frozen_folds[fold]
        require(int(frozen.get('fold', fold)) == fold, 'Role-reuse audit fold identity differs')
        datasets = get_dataset_splits(args, all_data, f'splits_{fold}.csv')
        role_ids = {}
        for role, dataset in zip(('train', 'val', 'test'), datasets):
            require(dataset is not None and dataset.mode == role, 'Missing independent split')
            require(len(dataset.slide_data) == dataset.slide_data.case_id.nunique(), 'Patient not deduplicated')
            role_ids[role] = list(dataset.slide_data.case_id.astype(str))
            expected = list(map(str, frozen[{'train': 'train_ids', 'val': 'val_ids', 'test': 'test_ids'}[role]]))
            require(len(expected) == len(set(expected)) and set(role_ids[role]) == set(expected),
                    'Actual loader roles do not match frozen prototype/split reuse audit')
            for row in dataset.slide_data.itertuples(index=False):
                key = str(row.case_id)
                stem = str(row.slide_id)
                for suffix in ('.svs', '.ndpi', '.h5'):
                    if stem.lower().endswith(suffix):
                        stem = stem[:-len(suffix)]
                        break
                paths = [Path(d) / (stem + '.h5') for d in dataset.data_dir if (Path(d) / (stem + '.h5')).is_file()]
                require(paths, 'Missing selected first-slide feature source')
                path = paths[0].resolve()
                if key in records:
                    require(records[key]['path'] == str(path), 'Slide selection changed between folds')
                    continue
                with h5py.File(path, 'r') as handle:
                    shape = list(handle['features'].shape)
                    require(len(shape) == 2 and shape[1] == 1024 and shape[0] > 0, 'Invalid feature shape')
                    require(list(handle['coords'].shape) == [shape[0], 2], 'Invalid coordinate shape')
                stat = path.stat()
                records[key] = dict(path=str(path), n=shape[0], used=min(shape[0], CAP),
                                    sha256=sha(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        roles = [set(role_ids[k]) for k in ('train', 'val', 'test')]
        require(all(roles[a].isdisjoint(roles[b]) for a, b in ((0, 1), (0, 2), (1, 2))), 'Patient role overlap')
        folds.append(dict(fold=fold, **role_ids))
        outer.extend(role_ids['test'])
    require(len(outer) == len(set(outer)) == len(records), 'Outer-test folds do not cover eligible patients exactly once')
    fold_maxima = [max(records[case]['used'] for case in item['train']) for item in folds]
    return dict(dataset=args.fullbag_dataset, protocol=PROTOCOL, records=records, folds=folds, outer_test_count=len(outer),
                fold_inner_train_max_used=fold_maxima, global_inner_train_max_used=max(fold_maxima),
                probe_fold0_max_used=fold_maxima[0], frozen_role_membership_matches=True,
                frozen_role_reuse_audit_sha256=sha(reuse_path))


def actual_sampler_preflight(args):
    """Original event-aware sampling, with real inner-train censor flags only.

    Event exhaustion may intentionally leave censored training patients unused.
    This gate does not require full epoch coverage and does not change Cox.
    """
    import numpy as np
    from datasets_custom.make_datasets_utils import get_dataset_total, get_dataset_splits
    from utils.utils import Sampler_custom
    data = get_dataset_total(args)
    summaries = []
    for fold in range(5):
        args.current_fold = fold
        train, _, _ = get_dataset_splits(args, data, f'splits_{fold}.csv')
        censor = np.asarray(train.censorship)
        n = len(train)
        require(n >= 8 and censor.shape == (n,), 'Invalid inner-training sampler population')
        batch_counts, event_counts, unused = [], [], []
        for seed in (1, 2, 3):
            sampler = IsolatedEventSampler(Sampler_custom(censor, 8), seed, fold)
            for epoch in range(1, 101):
                sampler.set_epoch(epoch)
                before_py, before_np = random.getstate(), np.random.get_state()
                first = list(sampler)
                require(random.getstate() == before_py and
                        all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), before_np)),
                        'Real sampler consumes external RNG state')
                fresh = IsolatedEventSampler(Sampler_custom(censor, 8), seed, fold)
                fresh.set_epoch(epoch)
                require(first == list(fresh), 'Real sampler replay order differs')
                require(random.getstate() == before_py and
                        all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), before_np)),
                        'Fresh sampler replay consumes external RNG state')
                require(first and len(first) % 8 == 0 and len(first) == len(set(first))
                        and all(0 <= i < n for i in first), 'Sampler lost original distinct inner-train batch8')
                events = [int((censor[first[i:i+8]] == 0).sum()) for i in range(0, len(first), 8)]
                require(events and min(events) >= 1, 'Original Cox would see an event-free risk set')
                batch_counts.append(len(first) // 8)
                event_counts.extend(events)
                unused.append(1. - len(first) / n)
        summaries.append(dict(fold=fold, checked_epochs=300,
            minimum_batches_per_epoch=min(batch_counts), maximum_batches_per_epoch=max(batch_counts),
            minimum_observed_events_per_batch=min(event_counts), maximum_observed_events_per_batch=max(event_counts),
            minimum_unused_training_fraction=min(unused), maximum_unused_training_fraction=max(unused)))
    return dict(status='passed', dataset=args.fullbag_dataset, seeds=[1, 2, 3], epoch_range=[1, 100],
        checked_epochs=1500, original_sampler_unchanged=True, external_rng_unchanged=True,
        replay_sequence_equal=True, global_batch_size=8, all_batches_have_observed_event=True,
        coverage_policy='Event exhaustion may leave censored inner-training cases unused; full epoch coverage not required.',
        folds=summaries)


def preflight(cli):
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'CPU preflight must have empty CUDA mask')
    project, root, args = initialize(cli.project, cli.root, dataset=cli.dataset)
    import numpy as np
    import torch
    import runpy
    for folder in (project, root):
        for path in folder.rglob('*.py'):
            if '__pycache__' not in path.parts and 'source_snapshot' not in path.parts:
                ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    numeric = runpy.run_path(str(root / 'evaluate_fullbag.py'), run_name='preflight_numeric_policy')
    numeric['self_test']()
    numeric_policy = numeric['numeric_calibration']({})
    command = [sys.executable, '-B', str(root / 'test_sparse_dispatch.py'), '--source',
               str(root / 'source_before_fullbag_patch/models/pamoe_layers/pamoe.py'), '--utils-source',
               str(project / 'models/pamoe_layers/pamoe_utils.py'), '--patched-source', str(project / 'models/pamoe_layers/pamoe.py')]
    result = subprocess.run(command, text=True, capture_output=True)
    (root / 'preflight').mkdir(exist_ok=True)
    (root / 'preflight' / f'{cli.dataset}_sparse_cpu.log').write_text(result.stdout + result.stderr)
    require(result.returncode == 0, 'Sparse equivalence test failed; retain private CPU log')
    from datasets_custom.crsd_view_sampler import CRSDViewConfig, CRSDViewSampler
    from datasets_custom.dataset_patch import data_transform
    from utils.utils import Sampler_custom
    from lifelines.utils import concordance_index
    metric_rng = np.random.RandomState(171)
    for _ in range(100):
        times = metric_rng.randint(1, 20, 24)
        censors = metric_rng.randint(0, 2, 24)
        risks = metric_rng.randint(-3, 4, 24).astype(float)
        fixture = {i: dict(label=times[i], censorship=censors[i], pred=np.asarray([risks[i]])) for i in range(24)}
        require(abs(pair_cindex(fixture) - (1. - concordance_index(times, risks, 1 - censors))) < 1e-12,
                'Independent pairwise C-index tie handling differs')
    view = CRSDViewSampler(CRSDViewConfig(teacher_max_patches=CAP, student_ratio=.75, min_student_patches=128, seed=1))
    for raw_n in (149, 4096, 19999, 20000, 36966):
        n = min(raw_n, CAP)
        x = torch.arange(n, dtype=torch.float32)[:, None].repeat(1, 1024)
        coords = torch.arange(n, dtype=torch.int32)[:, None].repeat(1, 2)
        state = torch.get_rng_state().clone()
        output = view(x, coords, 'synthetic_no_patient')
        require(torch.equal(state, torch.get_rng_state()), 'View sampling consumes global RNG')
        require(output['teacher_count'] == n and torch.equal(output['teacher_features'], x), 'Teacher is not original prefix')
        count = min(n, max(128, math.ceil(.75 * n)))
        require(output['student_count'] == count and output['overlap'] == 1., 'Student ratio/subset changed')
        require(torch.equal(output['student_features'][:, 0].int(), output['student_coords'][:, 0]), 'View coordinates misaligned')
        noised, kept = data_transform(x, coords, drop_patches=False)
        require(noised.shape == x.shape and torch.equal(kept, coords), 'Ordinary noise transform drops patches')
    sampler = IsolatedEventSampler(Sampler_custom(np.asarray([0] * 80 + [1] * 40), 8), 1, 0)
    sampler.set_epoch(1)
    py, ns = random.getstate(), np.random.get_state()
    first = list(sampler)
    require(random.getstate() == py and all(np.array_equal(a, b) for a, b in zip(np.random.get_state(), ns)), 'Sampler leaks RNG state')
    require(len(first) == len(sampler) and first == list(sampler) and len(first) % 8 == 0, 'Sampler repeat/length failed')
    sampler.set_epoch(2)
    require(first != list(sampler), 'Epoch order unexpectedly unchanged')
    manifest = metadata_manifest(args)
    require(manifest['probe_fold0_max_used'] == manifest['global_inner_train_max_used'],
            'Registered fold0 probe does not cover largest capped inner-training bag across five folds')
    private_path = root / 'private_audits' / f'input_manifest_{cli.dataset}.json'
    require(not private_path.exists(), 'Data audit already exists; preserve evidence before retry')
    dump(private_path, manifest)
    sampler_path = root / 'preflight' / f'{cli.dataset}_sampler_cpu.json'
    require(not sampler_path.exists(), 'Sampler audit exists; preserve before technical retry')
    dump(sampler_path, actual_sampler_preflight(args))
    # Check the actual patched dataset boundary, not just an isolated sampler.
    from datasets_custom.make_datasets_utils import get_dataset_total, get_dataset_splits
    all_data = get_dataset_total(args)
    args.current_fold = 0
    splits = get_dataset_splits(args, all_data, 'splits_0.csv')
    checked = 0
    for dataset in splits:
        indices = sorted(range(len(dataset)), key=lambda i: manifest['records'][str(dataset.slide_data.iloc[i].case_id)]['n'])
        for i in (indices[0], indices[-1]):
            item = dataset[i]
            case = str(item[4] if len(item) == 5 else item[6])
            expected = manifest['records'][case]['used']
            require(len(item[0]) == expected, 'Dataset does not honor exact prefix20000')
            checked += 1
    probe = subprocess.run([sys.executable, '-B', str(root / 'fullbag_model_probe.py'), '--project', str(project),
                            '--root', str(root), '--dataset', cli.dataset, '--cpu-tests', '--output',
                            str(root / 'preflight' / f'{cli.dataset}_model_cpu.json')],
                           capture_output=True, text=True)
    (root / 'preflight' / f'{cli.dataset}_model_cpu.log').write_text(probe.stdout + probe.stderr)
    require(probe.returncode == 0, 'MIL CPU equivalence test failed; retain CPU log')
    values = [r['n'] for r in manifest['records'].values()]
    capped = [min(n, CAP) for n in values]
    dump(cli.output, dict(passed=True, dataset=cli.dataset, protocol=PROTOCOL, patch_budget_protocol=PROTOCOL,
                         max_patch_num=CAP, fullbag_input=False, maximum_patches=CAP,
                         input_audit_passed=True,
                         original_cox_sha256=COX_SHA, selected_first_slide_patients=len(values),
                         raw_patch_min=min(values), raw_patch_max=max(values), used_patch_max=max(capped),
                         probe_fold=0, probe_fold0_max_used=manifest['probe_fold0_max_used'],
                         global_inner_train_max_used=manifest['global_inner_train_max_used'],
                         longest_capped_inner_train_bag_all_folds_verified=True,
                         frozen_role_membership_matches=manifest['frozen_role_membership_matches'],
                         frozen_role_reuse_audit_sha256=manifest['frozen_role_reuse_audit_sha256'],
                         patients_exceeding_cap=sum(n > CAP for n in values), outer_test_folds=5,
                         private_manifest_sha256=sha(private_path), dataset_boundary_checks=checked,
                         sparse_cpu_passed=True,
                         sampler_cpu_sha256=sha(sampler_path), sampler_cpu_passed=True,
                         numeric_policy_cpu_passed=True,
                         historical_numeric_calibration_sha256=numeric_policy['calibration_sha256'],
                         model_cpu_sha256=sha(root / 'preflight' / f'{cli.dataset}_model_cpu.json')))


def strict(cli):
    project, root, args = initialize(cli.project, cli.root, cli.config, dataset=cli.dataset)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') in UUIDS, 'Strict inference requires one authorized UUID')
    if cli.model in ('pamoe_pair', 'pamoe_repr', 'rieg_pair', 'rieg_repr'):
        command = [sys.executable, '-B', str(root / 'evaluate_fullbag.py'), 'job', '--config', cli.config,
                   '--output', cli.output, '--job', cli.job, '--dataset', cli.dataset, '--project-root', str(project),
                   '--status', str(root / 'train/status' / (cli.job + '.json')),
                   '--summary', str(root / 'summaries' / (cli.job + '.csv')),
                   '--manifest', str(root / 'experiment_manifest.json'), '--strict-only']
    else:
        command = [sys.executable, '-B', str(root / 'train_fullbag_mil.py'), '--config', cli.config,
                   '--model', cli.model, '--dataset', cli.dataset, '--strict-only', '--output', cli.output]
    result = subprocess.run(command, cwd=project)
    require(result.returncode == 0, 'Strict re-inference failed; preserve the worker log')
    marker = read(Path(cli.output) / 'evaluation_complete.json')
    require(marker.get('passed') is True or marker.get('status') in ('passed', 'complete', 'PASS'), 'Strict marker not passed')


def pair_cindex(records, censored=True):
    """Independent pairwise equivalent of lifelines risk C-index, including ties."""
    items = list(records.values())
    concordant, comparable = 0., 0
    for i, a in enumerate(items):
        ta, ca, ra = float(a['label']), int(a['censorship']), float(a['pred'].reshape(-1)[0])
        require(math.isfinite(ra), 'Nonfinite saved risk')
        for b in items[i + 1:]:
            tb, cb, rb = float(b['label']), int(b['censorship']), float(b['pred'].reshape(-1)[0])
            ea, eb = (1 - ca, 1 - cb) if censored else (1, 1)
            if ta == tb:
                if ea == eb:
                    continue
                earlier_r, later_r = (ra, rb) if ea else (rb, ra)
            elif ta < tb and ea:
                earlier_r, later_r = ra, rb
            elif tb < ta and eb:
                earlier_r, later_r = rb, ra
            else:
                continue
            comparable += 1
            concordant += 1. if earlier_r > later_r else .5 if earlier_r == later_r else 0.
    require(comparable > 0, 'No comparable pairs')
    return concordant / comparable


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(cli):
    import numpy as np
    import pandas as pd
    import yaml
    root, project = Path(cli.root), Path(cli.project)
    require(root.resolve() == RUN_ROOT and project.resolve() == PROJECT_ROOT, 'Unauthorized aggregation roots')
    require(cli.dataset in DATASETS, 'Registered cohort required')
    require(cli.seed in (1, 2, 3), 'Fixed seed only')
    input_path = root / 'private_audits' / f'input_manifest_{cli.dataset}.json'
    cpu_evidence = read(root / 'preflight' / f'{cli.dataset}_fullbag_cpu.json')
    require(sha(input_path) == cpu_evidence['private_manifest_sha256'], 'Frozen input manifest changed')
    require(sha(root / 'private_data_reuse_audit.json') == cpu_evidence['frozen_role_reuse_audit_sha256'],
            'Frozen role reuse audit changed')
    inputs = read(input_path)
    require(inputs['dataset'] == cli.dataset, 'Wrong cohort input manifest')
    # Recheck source bytes, not just size/mtime, once per completed seed.
    for record in inputs['records'].values():
        require(sha(record['path']) == record['sha256'], 'Frozen feature source changed')
    jobs = [j for j in read(root / 'experiment_manifest.json') if j['seed'] == cli.seed and j['dataset'] == cli.dataset]
    require(len(jobs) == 4, 'Expected four ablation models')
    summary_rows, fold_rows, input_rows, checkpoint_rows = [], [], [], []
    evidence_hashes = {str(input_path): sha(input_path)}
    for j in jobs:
        job = j['job']
        cfg = yaml.safe_load(Path(j['config']).read_text())
        require(cfg.get('fullbag_dataset') == cli.dataset and cfg['seed'] == cli.seed, 'Aggregate config/cohort/seed differs')
        protocol(Namespace(**cfg))
        for phase in ('smoke', 'probe', 'train', 'evaluation'):
            path = root / phase / 'status' / (job + '.json')
            require(read(path)['exit_code'] == 0, 'A required model phase did not succeed')
            evidence_hashes[str(path)] = sha(path)
        marker = root / 'evaluations' / job / 'evaluation_complete.json'
        evidence = read(marker)
        require(evidence.get('passed') is True or evidence.get('status') in ('passed', 'complete', 'PASS'), 'Missing strict success')
        evidence_hashes[str(marker)] = sha(marker)
        summary = root / 'summaries' / (job + '.csv')
        frame = pd.read_csv(summary).set_index('folds')
        require(len(frame) == 7 and set(frame.index) == {*(f'splits_{i}' for i in range(5)), 'average', 'std'}, 'Incomplete summary')
        result_dirs = list(Path(cfg['results_dir']).rglob('splits_0.csv_val_results.pkl'))
        require(len(result_dirs) == 1, 'Ambiguous formal patient prediction source')
        results = result_dirs[0].parent
        values = []
        for fold in range(5):
            saved_path = results / f'splits_{fold}.csv_val_results.pkl'
            with saved_path.open('rb') as handle:
                saved = pickle.load(handle)
            require(set(map(str, saved['test'])) == set(inputs['folds'][fold]['test']), 'Final outer-test patients mismatch')
            value = pair_cindex(saved['test'])
            require(abs(value - float(frame.loc[f'splits_{fold}', 'test_cindex'])) < 1e-10, 'Independent pair C-index mismatch')
            require(abs(pair_cindex(saved['test'], False) - float(frame.loc[f'splits_{fold}', 'test_cindex_all'])) < 1e-10,
                    'Independent uncensored C-index mismatch')
            values.append(value)
            evidence_hashes[str(saved_path)] = sha(saved_path)
            diagnostic = root / 'train/fullbag_diagnostics' / job / f'fold_{fold}.jsonl'
            evidence_hashes[str(diagnostic)] = sha(diagnostic)
            records = [json.loads(line) for line in diagnostic.read_text().splitlines() if line.strip()]
            training = [r for r in records if r['phase'] == 'train']
            require(training and [r['phase_step'] for r in training] == list(range(1, len(training) + 1)), 'Noncontinuous input records')
            all_counts = []
            for r in records:
                require(r['protocol'] == PROTOCOL and r['all_expected_patches_used'], 'Input budget audit not passed')
                require((r['teacher_counts'] is not None) == (r['phase'] == 'train' and j['model'] in ('pamoe_pair', 'pamoe_repr', 'rieg_pair', 'rieg_repr')),
                        'Teacher/student input diagnostics missing or assigned to the wrong model')
                roles = set(inputs['folds'][fold][r['phase']])
                require(set(r['case_ids']) <= roles, 'Input patients outside their frozen role')
                expected = [inputs['records'][key]['used'] for key in r['case_ids']]
                require(r['raw_counts'] == [inputs['records'][key]['n'] for key in r['case_ids']], 'Raw patch count mismatch')
                if r['teacher_counts'] is not None:
                    require(r['teacher_counts'] == expected, 'Teacher patch budget mismatch')
                    expected = [min(n, max(128, math.ceil(.75 * n))) for n in expected]
                require(r['used_counts'] == expected, 'Actual patch budget mismatch')
                if r['phase'] == 'train':
                    require(r['actual_batch_size'] == len(set(r['case_ids'])) == 8, 'Silent global batch shrink')
                all_counts.extend(r['used_counts'])
            if j['is_mil']:
                batch_path = results / f'fold_{fold}_batches.jsonl'
                terminal_path = results / f'fold_{fold}_evidence.json'
                terminal = read(terminal_path)['last_global_step']
                evidence_hashes[str(terminal_path)] = sha(terminal_path)
            else:
                batch_path = root / 'train/batch_diagnostics' / job / f'fold_{fold}.jsonl'
                terminal_path = results / f's_{fold}_terminal_metadata.json'
                terminal = read(terminal_path)['last_global_step']
                evidence_hashes[str(terminal_path)] = sha(terminal_path)
                if j['model'] in ('pamoe_pair', 'pamoe_repr', 'rieg_pair', 'rieg_repr'):
                    import torch
                    last_path = results / f's_{fold}_last_checkpoint.pt'
                    last = torch.load(last_path, map_location='cpu', weights_only=False)
                    require(int(last['global_step']) == terminal, 'Last CRSD checkpoint step differs from terminal/logs')
                    del last
            batches = [json.loads(line) for line in batch_path.read_text().splitlines() if line.strip()]
            evidence_hashes[str(batch_path)] = sha(batch_path)
            require(len(batches) == len(training) == terminal and [r['global_step'] for r in batches] == list(range(1, terminal + 1)),
                    'Original batch records/input records/global step do not agree')
            metadata_path = results / f's_{fold}_checkpoint_metadata.json'
            metadata = read(metadata_path)
            evidence_hashes[str(metadata_path)] = sha(metadata_path)
            selected = int(metadata.get('selected_epoch', metadata.get('epoch')))
            require(1 <= selected <= 100 and int(metadata['global_step']) <= terminal, 'Invalid selected checkpoint metadata')
            cp = results / f's_{fold}_maxcindex_checkpoint.pt'
            require(sha(cp) == metadata['checkpoint_sha256'], 'Selected checkpoint SHA mismatch')
            evidence_hashes[str(cp)] = sha(cp)
            checkpoint_rows.append(dict(dataset=cli.dataset, seed=cli.seed, model=j['model'], fold=fold, selected_epoch=selected,
                                        selected_global_step=metadata['global_step'], final_global_step=terminal,
                                        selected_before_full_warmup=selected < 15,
                                        early_stop_epoch_threshold=int(cfg['early_stop_epoch']), patience=int(cfg['early_stop_patience'])))
            fold_rows.append(dict(dataset=cli.dataset, seed=cli.seed, model=j['model'], fold=fold, test_cindex=value))
            input_rows.append(dict(dataset=cli.dataset, seed=cli.seed, model=j['model'], fold=fold, protocol=PROTOCOL,
                                   original_training_batches=terminal, batch_size=8, used_patch_min=min(all_counts),
                                   used_patch_max=max(all_counts), cap=CAP, mismatches=0))
        require(abs(np.mean(values) - float(frame.loc['average', 'test_cindex'])) < 1e-10, 'Mean mismatch')
        require(abs(np.std(values, ddof=0) - float(frame.loc['std', 'test_cindex'])) < 1e-10, 'Population SD mismatch')
        summary_rows.append(dict(dataset=cli.dataset, seed=cli.seed, model=j['model'], **{f'fold{i}': v for i, v in enumerate(values)},
                                 mean=float(np.mean(values)), std_population=float(np.std(values, ddof=0)), protocol=PROTOCOL))
        evidence_hashes[str(summary)] = sha(summary)
    out = root / 'aggregates'
    for suffix, rows in (('summary', summary_rows), ('fold_metrics', fold_rows), ('input_summary', input_rows), ('checkpoint_summary', checkpoint_rows)):
        write_csv(out / f'{cli.dataset}_seed{cli.seed}_{suffix}.csv', rows)
    dump(out / f'{cli.dataset}_seed{cli.seed}_audit.json', dict(passed=True, dataset=cli.dataset, seed=cli.seed, protocol=PROTOCOL,
         models=4, folds=20, independent_pair_cindex=True, input_audit_passed=True, evidence_sha256=evidence_hashes))
    dump(out / f'{cli.dataset}_seed{cli.seed}_complete.json', dict(status='passed', passed=True, dataset=cli.dataset, seed=cli.seed, protocol=PROTOCOL,
         patch_budget_protocol=PROTOCOL, max_patch_num=CAP, fullbag_input=False,
         input_audit_passed=True, models=summary_rows, model_count=4, folds=20, fixed_seed1_protocol=True,
         outcome_dependent=False, public_summary_sha256=sha(out / f'{cli.dataset}_seed{cli.seed}_summary.csv'),
         aggregate_sha256={str(out / f'{cli.dataset}_seed{cli.seed}_{suffix}.{extension}'):
                           sha(out / f'{cli.dataset}_seed{cli.seed}_{suffix}.{extension}')
                           for suffix, extension in [('summary', 'csv'), ('fold_metrics', 'csv'), ('input_summary', 'csv'),
                                                     ('checkpoint_summary', 'csv'), ('audit', 'json')]}))
    print(f'{cli.dataset}_SEED_{cli.seed}_COMPLETE_4_ABLATIONS_20_FOLDS_AUDITED', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('preflight', 'strict', 'aggregate'))
    parser.add_argument('--project', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--output')
    parser.add_argument('--config')
    parser.add_argument('--job')
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int)
    cli = parser.parse_args()
    globals()[cli.action](cli)


if __name__ == '__main__':
    main()
