import traceback
from torch.nn import DataParallel
from utils.core_funcs import *
from utils.core_funcs import _crsd_loss_modes
from torch.utils.data import DataLoader
import time
from torch.cuda import OutOfMemoryError

from utils.utils import my_list_collate_fn
from utils.utils import my_default_collate_fn
from utils.utils import NativeScalerWithGradNormCount as NativeScaler
from models.crsd_projector import CRSDProjector
from utils.ema_teacher import make_ema_teacher
from utils.crsd_checkpoint import (
    build_crsd_checkpoint, load_crsd_checkpoint, load_best_student_checkpoint,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(datasets: tuple, args: Namespace, cur=0, bar=True):
    """   
        train for a single fold
    """
    args._review2_diagnostics_fold = int(cur)
    print('Training Fold {}!'.format(cur))
    writer_dir = os.path.join(args.results_dir, str(cur))
    os.makedirs(writer_dir, exist_ok=True)
    if args.log_data:
        from tensorboardX import SummaryWriter
        writer = SummaryWriter(writer_dir, flush_secs=15)
    else:
        writer = None

    print('Init train/val/test splits...', end=' ')
    train_split, val_split, test_split = datasets
    if test_split != None:
        save_splits(datasets, ['train', 'val', 'test'], os.path.join(args.results_dir, f'splits_{cur}.csv'))
    else:
        save_splits((train_split, val_split), ['train', 'val'], os.path.join(args.results_dir, f'splits_{cur}.csv'))

    print('Done!')
    print("Training on {} samples".format(len(train_split)))
    print("Validating on {} samples".format(len(val_split)))

    gpu_ids = args.gpu_ids
    print('gpu_ids', gpu_ids)
    if not isinstance(gpu_ids, list):
        gpu_ids = [gpu_ids]
    torch.cuda.set_device(gpu_ids[0])

    raw_model = get_model(args)
    # print(model)
    print('model', type(raw_model), flush=True)

    virtual_dp_chunks = int(getattr(args, 'virtual_dp_chunks', 1))
    if virtual_dp_chunks > 1:
        if len(gpu_ids) != 1:
            raise ValueError(
                f'virtual_dp_chunks={virtual_dp_chunks} is a single-GPU emulation mode; '
                f'configure exactly one physical gpu_id, got {gpu_ids}'
            )
        # Preserve "module.*" checkpoint keys used by the original DataParallel runs.
        model = DataParallel(raw_model, device_ids=gpu_ids)
        print(
            f'Virtual DataParallel enabled: 1 physical GPU emulates '
            f'{virtual_dp_chunks} replicas; mode={getattr(args, "virtual_dp_mode", "replay")}',
            flush=True,
        )
    else:
        model = DataParallel(raw_model, device_ids=gpu_ids)

    loss_fn = get_loss(args)
    print(args.bag_loss)
    print('loss_fn', type(loss_fn))

    if hasattr(args, 'pretrained_pth'):
        print('pretrained_pth:', args.pretrained_pth)
        ags2 = Namespace()
        ags2.yml_opt_path = args.pretrained_pth
        pretrained_pth = f"{get_args(ags2).results_dir}/s_0_maxcindex_checkpoint.pt"
        print('load checkpoint from:', pretrained_pth)
        model.load_state_dict(torch.load(pretrained_pth, map_location='cpu'))

    model = model.cuda()
    print('Done!')

    crsd_components = None
    if crsd_is_active(args):
        raw_student = model.module if isinstance(model, DataParallel) else model
        teacher_model = make_ema_teacher(raw_student).cuda()
        _, _, use_repr = _crsd_loss_modes(args)
        student_projector = teacher_projector = None
        if use_repr and bool(getattr(args, 'crsd_use_projector', True)):
            embedding_dim = int(getattr(raw_student, 'slide_embedding_dim', 512))
            student_projector = CRSDProjector(
                embedding_dim,
                int(getattr(args, 'crsd_projector_hidden_dim', 256)),
                int(getattr(args, 'crsd_projector_dim', 128)),
            ).cuda()
            teacher_projector = make_ema_teacher(student_projector).cuda()
        crsd_components = {
            'teacher_model': teacher_model,
            'student_projector': student_projector,
            'teacher_projector': teacher_projector,
            'global_step': 0,
            'ema_decay_current': 0.0,
        }
        print('[CRSD] EMA teacher and training components initialized', flush=True)

    print('Init Loaders...')
    my_collate_fn = my_list_collate_fn

    if args.task == 'survival':
        print('batch_size:', args.batch_size, flush=True)
        from fullbag_support import IsolatedEventSampler
        train_batch_sampler = IsolatedEventSampler(
            Sampler_custom(np.array(train_split.censorship), args.batch_size), args.seed, cur)
        # train_batch_sampler = Sampler_custom_multidataset(train_split.censorship, train_split.dataset, args.batch_size)
        print(type(train_batch_sampler))
        train_loader = DataLoader(
            train_split,
            batch_size=args.batch_size,
            sampler=train_batch_sampler,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory,
            drop_last=True,
            collate_fn=my_collate_fn
        )
    else:
        train_loader = DataLoader(
            train_split, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.pin_memory,
            drop_last=True, shuffle=True, collate_fn=my_collate_fn
        )
    bs = 1
    val_loader = DataLoader(val_split, batch_size=bs, num_workers=args.num_workers,
                            shuffle=False, collate_fn=my_collate_fn)
    if test_split != None:
        test_loader = DataLoader(test_split, batch_size=bs, num_workers=args.num_workers,
                                 shuffle=False, collate_fn=my_collate_fn)
    else:
        test_loader = None
    print('Done!')

    print('Setup EarlyStopping...')
    if args.task == 'survival':
        EarlyStopping_fn = EarlyStopping_cindex
    else:
        EarlyStopping_fn = EarlyStopping_bacc
        # EarlyStopping_fn = EarlyStopping_loss
    print('EarlyStopping_fn', EarlyStopping_fn)
    if args.early_stopping:
        early_stop_patience = getattr(args, 'early_stop_patience', 5)
        early_stop_epoch = getattr(args, 'early_stop_epoch', 25)
        # early_stopping = EarlyStopping_fn(warmup=0, patience=15, stop_epoch=25, verbose=True)
        early_stopping = EarlyStopping_fn(warmup=0, patience=early_stop_patience, stop_epoch=early_stop_epoch, verbose=True)
        # early_stopping = EarlyStopping_fn(warmup=0, patience=0, stop_epoch=0, verbose=True)
    else:
        early_stopping = None
    print('Done!', flush=True)

    # loss_scaler
    print('Init loss_scaler ...', end=' ')
    loss_scaler = NativeScaler()
    print('Done!', flush=True)

    print('Init optimizer ...', end=' ')
    optim_module = model
    if crsd_components is not None and crsd_components.get('student_projector') is not None:
        optim_module = torch.nn.ModuleList([model, crsd_components['student_projector']])
    optimizer = get_optim(optim_module, args)
    ## 动态学习率
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=1e-5, last_epoch=-1)
    # T_max=5, eta_min=1e-5
    # T_max=3, eta_min=1e-5
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5, eta_min=5e-6, last_epoch=-1)
    print('Done!', flush=True)

    args._review3_global_step = 0
    start_epoch = 1
    resume_path = getattr(args, 'resume_path', None)
    if crsd_components is not None and resume_path:
        start_epoch = load_crsd_checkpoint(
            resume_path, model, crsd_components['teacher_model'],
            crsd_components.get('student_projector'), crsd_components.get('teacher_projector'),
            optimizer, scheduler, loss_scaler, crsd_components, args, cur,
        )

    for epoch in range(start_epoch, args.max_epochs + 1):
        if hasattr(train_split, 'set_epoch'):
            train_split.set_epoch(epoch)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        st = time.time()
        try:
            train_crsd_stats = train_loop_survival(
                epoch, model, train_loader, optimizer, args, writer, loss_fn,
                args.gc, loss_scaler=loss_scaler, bar=bar, crsd_components=crsd_components,
            )
            args._last_crsd_train_stats = train_crsd_stats
            print(f'Epoch: {epoch}, learning_rate:', optimizer.param_groups[0]['lr'])
            checkpoint_state = None
            if crsd_components is not None:
                checkpoint_state = build_crsd_checkpoint(
                    model, crsd_components['teacher_model'],
                    crsd_components.get('student_projector'), crsd_components.get('teacher_projector'),
                    optimizer, scheduler, loss_scaler, crsd_components, args, epoch, cur,
                    scheduler_step_pending=True,
                )
            stop = validate_survival(epoch, model, val_loader, args, early_stopping=early_stopping,
                                     writer=writer, results_dir=args.results_dir, cur=cur, bar=bar,
                                     checkpoint_state=checkpoint_state)
            if test_loader is not None and not bool(getattr(args, 'defer_test_until_final', False)):
                validate_survival(epoch, model, test_loader, args, early_stopping=None, writer=None,
                                  results_dir=args.results_dir, cur=cur, bar=bar, mode='test')
        except Exception as e:
            print(f'Epoch {epoch} error', flush=True)
            traceback.print_exc()
            if isinstance(e, OutOfMemoryError):
                print('OOM error', flush=True)
            else:
                print(e)
            raise
        scheduler.step()
        if crsd_components is not None:
            last_checkpoint = build_crsd_checkpoint(
                model, crsd_components['teacher_model'],
                crsd_components.get('student_projector'), crsd_components.get('teacher_projector'),
                optimizer, scheduler, loss_scaler, crsd_components, args, epoch, cur,
                scheduler_step_pending=False,
            )
            torch.save(last_checkpoint, os.path.join(args.results_dir, f's_{cur}_last_checkpoint.pt'))
        ed = time.time()
        print(f"Epoch {epoch} cost {ed - st}s", flush=True)
        print()
        if stop:
            print('early stop break', flush=True)
            break
        gc.collect()

    from fullbag_support import record_terminal
    record_terminal(args, epoch)

    ckpt_path = os.path.join(args.results_dir, f"s_{cur}_maxcindex_checkpoint.pt")
    if os.path.exists(ckpt_path):
        if crsd_components is not None:
            load_best_student_checkpoint(ckpt_path, model)
        else:
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    else:
        print(f'warning: checkpoint not found, use current model weights: {ckpt_path}', flush=True)
    eval_model = model.module if isinstance(model, DataParallel) else model
    eval_model = eval_model.to(torch.device(f'cuda:{gpu_ids[0]}'))

    print('summary_survival val split')
    patient_results, metrics_dict = summary_survival(
        eval_model,
        val_loader,
        bar=bar,
        mode='val',
        args=args,
        results_dir=args.results_dir,
        cur=cur,
    )
    print('Val: ', end=' ')
    for key, it in metrics_dict.items():
        print(f"{key}: {it:.4f}", end=' ', flush=True)
    print()
    fin_patient_results = {'val': patient_results}

    if test_loader is not None:
        patient_results_tst, metrics_dict_tst = summary_survival(
            eval_model,
            test_loader,
            bar=bar,
            mode='test',
            args=args,
            results_dir=args.results_dir,
            cur=cur,
        )
        print('Test: ', end=' ')
        for key, it in metrics_dict.items():
            print(f"{key}: {it:.4f}", end=' ', flush=True)
        print()
        fin_patient_results = {'val': patient_results}

        metrics_dict.update(metrics_dict_tst)
        fin_patient_results['test'] = patient_results_tst

    if crsd_is_active(args):
        metrics_dict.update({
            'val_crsd_pair_loss': np.nan,
            'val_crsd_repr_loss': np.nan,
            'val_crsd_pair_count': np.nan,
            'val_crsd_teacher_pair_accuracy': np.nan,
            'val_crsd_repr_cosine': np.nan,
            'crsd_pair_lambda': float(args.crsd_pair_lambda),
            'crsd_repr_lambda': float(args.crsd_repr_lambda),
            'crsd_ema_decay': float(args.crsd_ema_decay),
            'crsd_student_ratio': float(args.crsd_student_ratio),
            'crsd_start_epoch': int(args.crsd_start_epoch),
            'crsd_ramp_epochs': int(args.crsd_ramp_epochs),
            'crsd_ablation_mode': str(args.crsd_ablation_mode),
        })
        for key, value in getattr(args, '_last_crsd_train_stats', {}).items():
            metrics_dict[f'last_epoch_train_{key}'] = value

    if writer is not None:
        writer.close()
    del train_loader, val_loader, test_loader, optimizer, loss_scaler
    del model, eval_model, raw_model
    if crsd_components is not None:
        del crsd_components
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fin_patient_results, metrics_dict
