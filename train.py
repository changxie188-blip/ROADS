from utils.utils import ordered_yaml, seed_torch, get_args, configure_cuda_math
from argparse import Namespace
import argparse
import torch
import os
from datasets_custom.make_datasets_utils import get_dataset_total, get_dataset_splits
from timeit import default_timer as timer
from utils.core_utils import train
from utils.file_utils import save_pkl, load_pkl
import gc
import numpy as np
import copy
import pandas as pd
import warnings
import re

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(args, dataset_all):
    split_list = os.listdir(args.split_dir)
    split_list = [x for x in split_list if x.startswith('splits_') and x.endswith('.csv')]
    split_list.sort()
    k_start = int(getattr(args, 'k_start', -1))
    k_end = int(getattr(args, 'k_end', -1))
    if k_start >= 0:
        stop = len(split_list) if k_end < 0 else min(k_end, len(split_list))
        split_list = split_list[k_start:stop]
        if not split_list:
            raise ValueError(f'No folds selected by k_start={k_start}, k_end={k_end}')
    print('split_list', split_list)

    if args.train_mode == 'graph':
        from utils.core_utils_graph import train_graph
        train_func = train_graph
    elif args.train_mode == 'patch':
        train_func = train
    else:
        raise NotImplementedError
    print('train_func', train_func)

    results_dict = {}
    folds = copy.deepcopy(split_list)
    folds = [x.rstrip('.csv') for x in folds]
    folds.append('average')
    folds.append('std')
    results_dict['folds'] = folds

    for i, csv_nm in enumerate(split_list):
        print(f"Start Fold {i}, csv: {csv_nm}")
        start = timer()
        seed_torch(args.seed)
        fold_match = re.search(r'(\d+)(?=\.csv$)', csv_nm)
        args.current_fold = int(fold_match.group(1)) if fold_match else i

        if bool(getattr(args, 'nested_protocol', False)):
            args.prototype_path = os.path.join(args.nested_prototype_root, f'fold_{args.current_fold}', f'{args.project_name}.pt')
        ### Gets the Train + Val Dataset Loader.
        train_dataset, val_dataset, test_dataset = get_dataset_splits(args, dataset_all, csv_nm)
        print(f'training: {len(train_dataset)}, validation: {len(val_dataset)}', flush=True)
        if test_dataset is not None:
            print(f'testing: {len(test_dataset)}', flush=True)
        datasets = (train_dataset, val_dataset, test_dataset)

        patient_results, metrics_dict = train_func(datasets, args, cur=args.current_fold, bar=args.bar)
        save_pkl(f"{args.results_dir}/{csv_nm}_val_results.pkl", patient_results)

        for key, value in metrics_dict.items():
            print(key, value)
            if i == 0:
                results_dict[key] = []
            results_dict[key].append(value)

        end = timer()
        print(f'Fold {i} Time: {(end - start):.2f} seconds')
        print()
        gc.collect()

    for key, value in results_dict.items():
        if key == 'folds':
            continue
        tmp_list = copy.deepcopy(results_dict[key])
        if all(isinstance(item, (int, float, np.integer, np.floating)) for item in tmp_list):
            results_dict[key].append(np.nanmean(tmp_list) if not all(pd.isna(item) for item in tmp_list) else np.nan)
            results_dict[key].append(np.nanstd(tmp_list) if not all(pd.isna(item) for item in tmp_list) else np.nan)
        else:
            results_dict[key].append(tmp_list[0] if tmp_list else '')
            results_dict[key].append('')

    results_latest_df = pd.DataFrame(results_dict)

    results_latest_df.to_csv(f"{args.results_dir}/summary_latest_{str(args.param_code)}_{str(args.exp_code)}.csv",
                             index=False)

    csv_combine_pth = f'./summary_latest_val_in_train/{args.which_splits}/{args.model_type}/'
    os.makedirs(csv_combine_pth, exist_ok=True)
    results_latest_df.to_csv(f"{csv_combine_pth}/summary_{str(args.param_code)}_{str(args.exp_code)}.csv",
                             index=False)
    print()
    # print(results_latest_df, flush=True)
    print(results_latest_df.to_string(float_format='{:.4f}'.format), flush=True)

    print()

    return results_latest_df


parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='survival')
parser.add_argument('--project_name', type=str, default='PAAD')
parser.add_argument('--yml_opt_path', type=str, default='transmil_pamoe')
parser.add_argument('--model_type', choices=['transmil_pamoe', 'pamoe_mlp', 'mlp_rtig'], default=None)
parser.add_argument('--crsd_enable', action='store_true', default=None)
parser.add_argument('--crsd_ablation_mode', choices=['baseline', 'pair_only', 'repr_only', 'crsd_full', 'full_all_pairs'], default=None)
parser.add_argument('--crsd_teacher_max_patches', type=int, default=None)
parser.add_argument('--crsd_student_ratio', type=float, default=None)
parser.add_argument('--crsd_min_student_patches', type=int, default=None)
parser.add_argument('--crsd_view_sampling', choices=['subset', 'independent'], default=None)
parser.add_argument('--crsd_ema_decay', type=float, default=None)
parser.add_argument('--crsd_ema_schedule', choices=['constant', 'warm'], default=None)
parser.add_argument('--crsd_teacher_temperature', type=float, default=None)
parser.add_argument('--crsd_student_temperature', type=float, default=None)
parser.add_argument('--crsd_pair_filter', choices=['correct', 'all'], default=None)
parser.add_argument('--crsd_min_pair_confidence', type=float, default=None)
parser.add_argument('--crsd_confidence_gamma', type=float, default=None)
parser.add_argument('--crsd_pair_lambda', type=float, default=None)
parser.add_argument('--crsd_repr_lambda', type=float, default=None)
parser.add_argument('--crsd_start_epoch', type=int, default=None)
parser.add_argument('--crsd_ramp_epochs', type=int, default=None)
projector_group = parser.add_mutually_exclusive_group()
projector_group.add_argument('--crsd_use_projector', dest='crsd_use_projector', action='store_true', default=None)
projector_group.add_argument('--crsd_no_projector', dest='crsd_use_projector', action='store_false', default=None)
parser.add_argument('--crsd_projector_hidden_dim', type=int, default=None)
parser.add_argument('--crsd_projector_dim', type=int, default=None)
parser.add_argument('--crsd_eval_view_stability', action='store_true', default=None)
parser.add_argument('--crsd_eval_num_views', type=int, default=None)
parser.add_argument('--resume_path', type=str, default=None)
parser.add_argument('--k_start', type=int, default=None)
parser.add_argument('--k_end', type=int, default=None)
parser.add_argument('--max_epochs', type=int, default=None)
args = parser.parse_args()

if __name__ == "__main__":
    cli_overrides = {
        key: value for key, value in vars(args).items()
        if key not in {'task', 'project_name', 'yml_opt_path'} and value is not None
    }
    args = get_args(args, added_dict=cli_overrides)
    configure_cuda_math(args)
    seed_torch(args.seed)

    # view settings
    settings = {}
    for key, value in args.__dict__.items():
        settings[key] = value
    print("################# Settings ###################")
    for key, val in settings.items():
        print("{}:  {}".format(key, val))
    print("################# Settings Finish ###################")
    print(flush=True)
    os.makedirs(args.results_dir, exist_ok=True)
    with open(args.results_dir + '/experiment_{}.txt'.format(args.exp_code), 'w') as f:
        print(settings, file=f)
    f.close()

    # init dataset
    dataset_all = get_dataset_total(args)

    start = timer()
    results = main(args, dataset_all)
    end = timer()
    print("finished!")
    print("end script")
    print('Script Time: %f seconds' % (end - start))
