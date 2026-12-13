import random
import os

from torch import inf
import torch
import numpy as np

from torch.utils.data.sampler import Sampler
import torch.optim as optim

import yaml
from argparse import Namespace

try:
    from yaml import CLoader as Loader, CDumper as Dumper
except ImportError:
    from yaml import Loader, Dumper
from collections import OrderedDict
from torch.utils.data.dataloader import default_collate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ordered_yaml():
    """
    yaml orderedDict support
    """
    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper


def pad_batch(data, batch, max_input_len=np.inf, get_mask=True, seed=None):
    """
        input:
        h_node: node features (N,dim)
        batch: batch information from pyg (N,1)
        max_input_len: max node num per batch (1)

        output:
        padded_h_node: batched features (b,n,dim)
        src_padding_mask: (b,n) 标记哪几个节点是有效节点

        num_nodes: 节点数量
        masks: bool mask list [(n,1), (n,1)]
        max_num_nodes
    """
    num_batch = batch[-1] + 1
    num_nodes = []
    masks = []
    for i in range(num_batch):
        mask = batch.eq(i)  # n*1 bool掩码
        masks.append(mask)
        num_node = mask.sum()
        num_nodes.append(num_node)

    max_num_nodes = min(max(num_nodes), max_input_len)
    padded_h_node = data.new(num_batch, max_num_nodes, data.size(-1)).fill_(0)  # b * n * k
    src_padding_mask = data.new(num_batch, max_num_nodes).fill_(0).bool()  # b * n

    for i, mask in enumerate(masks):
        if num_node > max_num_nodes:
            # 随机采样node
            random_indices = torch.randperm(num_node)
            selected_indices = random_indices[:max_num_nodes]
            selected_indices.sort()
            padded_h_node[i, :max_num_nodes] = data[mask][selected_indices]
        else:
            padded_h_node[i, :num_node] = data[mask][:num_node]
        src_padding_mask[i, :num_node] = True  # [b, s]

    if get_mask:
        return padded_h_node, src_padding_mask, num_nodes, masks, max_num_nodes
    return padded_h_node, src_padding_mask


def my_list_collate_fn(batch):
    if not batch or any(x is None for x in batch):
        raise RuntimeError('Missing patient: refusing silently reduced batch')
    batch = list(batch)
    transposed_batch = list(zip(*batch))
    collated_data = [list(items) for items in transposed_batch]
    return collated_data


def my_default_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    return default_collate(batch)


def get_optim(model, args, lr=None):
    if lr is None:
        lr = args.lr
    if args.opt == "adam":
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=args.reg)
    elif args.opt == 'sgd':
        optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, momentum=0.9,
                              weight_decay=args.reg)
    elif args.opt == 'adamw':
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=args.reg)
    else:
        raise NotImplementedError
    return optimizer


def print_network(net):
    num_params = 0
    num_params_train = 0
    print(net)

    for param in net.parameters():
        n = param.numel()
        num_params += n
        if param.requires_grad:
            num_params_train += n

    print('Total number of parameters: %d' % num_params)
    print('Total number of trainable parameters: %d' % num_params_train)


### Sets Seed for reproducible experiments.
def seed_torch(seed=7):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True



def configure_cuda_math(args):
    """Make A100 FP32/TF32 behavior explicit for reproducible comparisons."""
    if not bool(getattr(args, 'configure_cuda_math', False)) or not torch.cuda.is_available():
        return
    matmul_tf32 = bool(getattr(args, 'allow_tf32_matmul', False))
    cudnn_tf32 = bool(getattr(args, 'allow_tf32_cudnn', True))
    torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
    torch.backends.cudnn.allow_tf32 = cudnn_tf32
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high' if matmul_tf32 else 'highest')
    deterministic = bool(getattr(args, 'deterministic_algorithms', False))
    deterministic_warn_only = bool(getattr(args, 'deterministic_warn_only', True))
    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=deterministic_warn_only)
    except TypeError:
        torch.use_deterministic_algorithms(deterministic)
    print(
        'CUDA numeric settings:',
        f'matmul_tf32={matmul_tf32}, cudnn_tf32={cudnn_tf32}, '
        f'deterministic_algorithms={deterministic}, warn_only={deterministic_warn_only}',
        flush=True,
    )


import copy


def get_custom_exp_code(args):
    # param_code 模型参数 包括学习率 alpha
    # exp_code 数据集参数 包括使用的split，边类型
    param_code = args.model_type
    variant_tag = getattr(args, 'variant_tag', None)
    if variant_tag:
        param_code += '_%s' % variant_tag
    else:
        expert_types = getattr(args, 'expert_types', None)
        expert_type_proto = str(getattr(args, 'expert_type_proto', 'mlp')).lower()
        expert_type_extra = str(getattr(args, 'expert_type_extra', 'mlp')).lower()
        if expert_types is not None:
            param_code += '_mamba_hetero'
        elif expert_type_proto != 'mlp' or expert_type_extra != 'mlp':
            param_code += '_%s' % expert_type_proto
            if expert_type_extra != expert_type_proto:
                param_code += '_%s' % expert_type_extra

    param_code += '_%s' % args.bag_loss
    if bool(getattr(args, 'crsd_enable', False)):
        param_code += '_crsd_%s' % str(getattr(args, 'crsd_ablation_mode', 'crsd_full')).lower()
    args.param_code = param_code
    args.dataset_path = './dataset_csv'

    exp_code = args.project_name
    # exp_code = ''
    exp_code += '_%s' % args.split_dir
    if isinstance(args.data_dir, list):
        for x in args.data_dir:
            exp_code += '_%s' % x.split('/')[-1]
    else:
        exp_code += '_%s' % args.data_dir.split('/')[-1]
    exp_code += '_bs%s' % args.batch_size
    exp_code += '_mp%s' % args.max_patch_num
    patch_order_mode = getattr(args, 'patch_order_mode', 'stored')
    if patch_order_mode and patch_order_mode != 'stored':
        exp_code += '_order%s' % patch_order_mode

    args.exp_code = exp_code

    return args


class Sampler_custom(Sampler):
    def __init__(self, censorship, batch_size):
        # super().__init__()
        event_list = np.where(np.array(censorship) == 0)[0]  # 0事件发生(死亡)
        censor_list = np.where(np.array(censorship) == 1)[0]  # 1存活

        print('init Sampler_custom')
        print('event_list', len(event_list))
        print('censor_list', len(censor_list))

        self.event_list = event_list
        self.censor_list = censor_list
        self.batch_size = batch_size

        self.min_event = 2
        if self.batch_size < 4:
            self.min_event = 1

        self.size = (len(event_list) + len(censor_list)) // batch_size

    def __iter__(self):
        # random.seed(int(time.time()))
        train_batch_sampler = []
        Event_idx = copy.deepcopy(self.event_list)
        Censored_idx = copy.deepcopy(self.censor_list)
        np.random.shuffle(Event_idx)
        np.random.shuffle(Censored_idx)

        Event_idx = list(Event_idx)
        Censored_idx = list(Censored_idx)
        while 1:
            if len(Event_idx) == 0 or (len(Event_idx) + len(Censored_idx)) < self.batch_size:
                break
            event_rate = random.uniform(0.2, 1)
            event_num = max(self.min_event, int(event_rate * self.batch_size))
            if len(Event_idx) < event_num:
                event_num = len(Event_idx)

            censor_num = self.batch_size - event_num
            if len(Censored_idx) < censor_num:
                censor_num = len(Censored_idx)
                event_num = self.batch_size - censor_num

            event_batch_select = random.sample(Event_idx, event_num)
            censor_batch_select = random.sample(Censored_idx, censor_num)

            Event_idx = list(set(Event_idx) - set(event_batch_select))
            Censored_idx = list(set(Censored_idx) - set(censor_batch_select))

            selected_list = event_batch_select + censor_batch_select
            random.shuffle(selected_list)
            train_batch_sampler.append(selected_list)

        random.shuffle(train_batch_sampler)
        self.size = len(train_batch_sampler)

        for idx in range(len(train_batch_sampler)):
            yield from train_batch_sampler[idx]

    def __len__(self):
        return int(self.size)


class Sampler_custom_graph(Sampler):
    def __init__(self, censorship, batch_size):
        event_list = np.where(np.array(censorship) == 0)[0]  # 0事件发生(死亡)
        censor_list = np.where(np.array(censorship) == 1)[0]  # 1存活

        print('init Sampler_custom')
        print('event_list', len(event_list))
        print('censor_list', len(censor_list))

        self.event_list = event_list
        self.censor_list = censor_list
        self.batch_size = batch_size

        self.min_event = 2
        if self.batch_size < 4:
            self.min_event = 1

        self.size = (len(event_list) + len(censor_list)) // batch_size

    def __iter__(self):
        # random.seed(int(time.time()))
        train_batch_sampler = []
        Event_idx = copy.deepcopy(self.event_list)
        Censored_idx = copy.deepcopy(self.censor_list)
        np.random.shuffle(Event_idx)
        np.random.shuffle(Censored_idx)

        Event_idx = list(Event_idx)
        Censored_idx = list(Censored_idx)
        while 1:
            if len(Event_idx) == 0 or (len(Event_idx) + len(Censored_idx)) < self.batch_size:
                break
            event_rate = random.uniform(0.2, 1)
            event_num = max(self.min_event, int(event_rate * self.batch_size))
            if len(Event_idx) < event_num:
                event_num = len(Event_idx)

            censor_num = self.batch_size - event_num
            if len(Censored_idx) < censor_num:
                censor_num = len(Censored_idx)
                event_num = self.batch_size - censor_num

            event_batch_select = random.sample(Event_idx, event_num)
            censor_batch_select = random.sample(Censored_idx, censor_num)

            Event_idx = list(set(Event_idx) - set(event_batch_select))
            Censored_idx = list(set(Censored_idx) - set(censor_batch_select))

            selected_list = event_batch_select + censor_batch_select
            random.shuffle(selected_list)
            train_batch_sampler.append(selected_list)

        random.shuffle(train_batch_sampler)
        self.size = len(train_batch_sampler)
        # print('run custom resample',len(train_batch_sampler))

        return iter(train_batch_sampler)

    def __len__(self):
        return int(self.size)


def get_args(args, added_dict=None, configs_dir='configs'):
    task = args.task
    project_nm = args.project_name
    print('project_name', project_nm)
    print('task', task)
    if not os.path.isfile(args.yml_opt_path) and '/configs/' not in args.yml_opt_path.replace('\\', '/'):
        args.yml_opt_path = f"./{configs_dir}/{task}/{args.yml_opt_path}"
    if '.yml' not in args.yml_opt_path:
        args.yml_opt_path = f"{args.yml_opt_path}.yml"
    print('args.yml_opt_path', args.yml_opt_path, flush=True)

    with open(args.yml_opt_path, mode='r') as f:
        loader, _ = ordered_yaml()
        config = yaml.load(f, loader)
        print(f"Loaded configs from {args.yml_opt_path}")
    args = Namespace(**config)

    if added_dict is not None:
        for key, value in added_dict.items():
            print(f'added_dict set args {key} to {value}', flush=True)
            setattr(args, key, value)

    args.project_name = project_nm
    print('Current project:', args.project_name)

    args.reg = float(args.reg)
    args.task = task

    args.mode = 'patch'

    if not hasattr(args, 'train_mode'):
        args.train_mode = 'patch'
    if not hasattr(args, 'use_fp16'):
        args.use_fp16 = False
    args.use_fp16 = bool(args.use_fp16)

    if not hasattr(args, 'proto_fold'):
        args.proto_fold = './prototypes'
    if not hasattr(args, 'variant_tag'):
        args.variant_tag = None
    if not hasattr(args, 'expert_type_proto'):
        args.expert_type_proto = 'mlp'
    if not hasattr(args, 'expert_type_extra'):
        args.expert_type_extra = 'mlp'
    if not hasattr(args, 'expert_types'):
        args.expert_types = None
    if not hasattr(args, 'expert_ffn_mults'):
        args.expert_ffn_mults = None
    if not hasattr(args, 'mamba_d_state'):
        args.mamba_d_state = 16
    if not hasattr(args, 'mamba_d_conv'):
        args.mamba_d_conv = 4
    if not hasattr(args, 'mamba_expand'):
        args.mamba_expand = 2
    if not hasattr(args, 'mamba_dropout'):
        args.mamba_dropout = 0.0
    if not hasattr(args, 'mamba_d_states'):
        args.mamba_d_states = None
    if not hasattr(args, 'mamba_d_convs'):
        args.mamba_d_convs = None
    if not hasattr(args, 'mamba_expands'):
        args.mamba_expands = None
    if not hasattr(args, 'mamba_depths'):
        args.mamba_depths = None
    if not hasattr(args, 'mamba_orders'):
        args.mamba_orders = None
    if not hasattr(args, 'routing_tau'):
        args.routing_tau = 1.0
    if not hasattr(args, 'router_spatial_lambda'):
        args.router_spatial_lambda = 0.0
    if not hasattr(args, 'router_spatial_k'):
        args.router_spatial_k = 4
    if not hasattr(args, 'router_spatial_feature_aware'):
        args.router_spatial_feature_aware = True
    if not hasattr(args, 'router_spatial_coord_sigma'):
        args.router_spatial_coord_sigma = 1.0
    if not hasattr(args, 'router_spatial_feat_sigma'):
        args.router_spatial_feat_sigma = 1.0
    if not hasattr(args, 'router_reliability_lambda'):
        args.router_reliability_lambda = 0.0
    if not hasattr(args, 'router_reliability_margin'):
        args.router_reliability_margin = 0.2
    if not hasattr(args, 'router_reliability_mode'):
        args.router_reliability_mode = 'confidence_weight'
    if not hasattr(args, 'router_entropy_lambda'):
        args.router_entropy_lambda = 0.0
    if not hasattr(args, 'router_entropy_target'):
        args.router_entropy_target = 1.2
    if not hasattr(args, 'router_risk_lambda'):
        args.router_risk_lambda = 0.0
    if not hasattr(args, 'expert_diversity_lambda'):
        args.expert_diversity_lambda = 0.0
    if not hasattr(args, 'learnable_tau'):
        args.learnable_tau = False
    if not hasattr(args, 'adaptive_tau'):
        args.adaptive_tau = False
    if not hasattr(args, 'use_expert_interaction_graph'):
        args.use_expert_interaction_graph = False
    if not hasattr(args, 'expert_graph_num_heads'):
        args.expert_graph_num_heads = 2
    if not hasattr(args, 'expert_graph_num_layers'):
        args.expert_graph_num_layers = 1
    if not hasattr(args, 'expert_graph_dropout'):
        args.expert_graph_dropout = 0.1
    if not hasattr(args, 'expert_graph_ffn_ratio'):
        args.expert_graph_ffn_ratio = 2.0
    if not hasattr(args, 'expert_graph_beta_init'):
        args.expert_graph_beta_init = 1.0
    if not hasattr(args, 'expert_graph_gamma_init'):
        args.expert_graph_gamma_init = 0.1
    if not hasattr(args, 'expert_graph_pooling'):
        args.expert_graph_pooling = 'attention'
    if not hasattr(args, 'expert_graph_detach_adjacency'):
        args.expert_graph_detach_adjacency = False
    if not hasattr(args, 'expert_graph_use_route_bias'):
        args.expert_graph_use_route_bias = True
    if not hasattr(args, 'expert_graph_use_identity_embedding'):
        args.expert_graph_use_identity_embedding = True
    if not hasattr(args, 'expert_graph_adjacency_mode'):
        args.expert_graph_adjacency_mode = 'route'
    if not hasattr(args, 'expert_graph_hard_adjacency_mask'):
        args.expert_graph_hard_adjacency_mask = False
    if not hasattr(args, 'expert_graph_shuffle_adjacency'):
        args.expert_graph_shuffle_adjacency = False
    if not hasattr(args, 'longvit_block_size'):
        args.longvit_block_size = 256
    if not hasattr(args, 'longvit_num_landmarks'):
        args.longvit_num_landmarks = 64
    if not hasattr(args, 'longvit_global_weight'):
        args.longvit_global_weight = 0.5
    if not hasattr(args, 'longvit_use_coord_pos'):
        args.longvit_use_coord_pos = True
    if not hasattr(args, 'max_patch_num'):
        args.max_patch_num = 20000
    if not hasattr(args, 'max_patch_num_eval'):
        args.max_patch_num_eval = args.max_patch_num
    if not hasattr(args, 'patch_order_mode'):
        args.patch_order_mode = 'stored'

    if not hasattr(args, 'virtual_dp_chunks'):
        args.virtual_dp_chunks = 1
    if not hasattr(args, 'virtual_dp_mode'):
        args.virtual_dp_mode = 'replay'
    if not hasattr(args, 'virtual_dp_preserve_rng'):
        args.virtual_dp_preserve_rng = True
    if not hasattr(args, 'virtual_dp_verify_replay'):
        args.virtual_dp_verify_replay = True
    if not hasattr(args, 'virtual_dp_replay_tolerance'):
        args.virtual_dp_replay_tolerance = 1e-5
    if not hasattr(args, 'allow_tf32_matmul'):
        args.allow_tf32_matmul = False
    if not hasattr(args, 'allow_tf32_cudnn'):
        args.allow_tf32_cudnn = True
    if not hasattr(args, 'deterministic_algorithms'):
        args.deterministic_algorithms = False
    if not hasattr(args, 'deterministic_warn_only'):
        args.deterministic_warn_only = True
    if not hasattr(args, 'configure_cuda_math'):
        args.configure_cuda_math = False

    crsd_defaults = {
        'crsd_enable': False,
        'crsd_ablation_mode': 'crsd_full',
        'crsd_teacher_max_patches': 4096,
        'crsd_student_ratio': 0.75,
        'crsd_min_student_patches': 128,
        'crsd_view_sampling': 'subset',
        'crsd_ema_decay': 0.995,
        'crsd_ema_schedule': 'warm',
        'crsd_teacher_temperature': 1.0,
        'crsd_student_temperature': 1.0,
        'crsd_pair_filter': 'correct',
        'crsd_min_pair_confidence': 0.1,
        'crsd_confidence_gamma': 1.0,
        'crsd_pair_lambda': 0.10,
        'crsd_repr_lambda': 0.05,
        'crsd_start_epoch': 5,
        'crsd_ramp_epochs': 10,
        'crsd_use_projector': True,
        'crsd_projector_hidden_dim': 256,
        'crsd_projector_dim': 128,
        'crsd_eval_view_stability': False,
        'crsd_eval_num_views': 3,
        'resume_path': None,
    }
    for key, value in crsd_defaults.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    args.crsd_enable = bool(args.crsd_enable)
    args.crsd_use_projector = bool(args.crsd_use_projector)
    if str(args.crsd_ablation_mode).lower() == 'baseline':
        # Baseline ablation is intentionally identical to the legacy path:
        # single view, no EMA/projector, and no second forward.
        args.crsd_enable = False

    if task == 'subtype':
        from datasets_custom.utils_labels import subtype_dict
        assert args.project_name in subtype_dict.keys()
        args.num_classes = len(subtype_dict[args.project_name])
    if args.task == 'survival':
        args.num_classes = 1
    elif args.task == 'staging':
        args.num_classes = 4
    else:
        assert hasattr(args, 'num_classes')
    # average setting for multi-classification metrics
    if not hasattr(args, 'average'):
        args.average = 'macro'

    # assert hasattr(args, 'pooling_method')
    if not hasattr(args, 'label_col'):
        if args.task == 'survival':
            args.label_col = 'survival_months'
        elif args.task == 'subtype':
            args.label_col = 'primary_diagnosis'
        elif args.task == 'staging':
            args.label_col = 'staging'
        else:
            raise NotImplementedError

    args.csv_path = args.csv_path.replace('(project_name)', args.project_name)
    args.split_dir = args.split_dir.replace('(project_name)', args.project_name)
    args.data_dir = args.data_dir.replace('(project_name)', args.project_name)

    if not hasattr(args, 'in_memory'):
        args.in_memory = False
    if not isinstance(args.data_dir, list):
        args.data_dir = [args.data_dir]

    if not hasattr(args, 'pin_memory'):
        args.pin_memory = True
    ### Creates Experiment Code from argparse + Folder Name to Save Results
    args = get_custom_exp_code(args)
    print("Experiment Name:", args.exp_code)
    args.results_dir = f"{args.results_dir}/{args.task}/{args.mode}_{args.model_type}/{args.which_splits}/" \
                       f"{str(args.param_code)}/{str(args.exp_code)}/"

    args.split_dir = os.path.join('./splits', args.task, args.which_splits, args.split_dir)
    print("split_dir", args.split_dir)
    assert os.path.isdir(args.split_dir)

    return args


from models.models_demo.model_transformer_pamoe import TransformerEncoder
from models.models_demo.model_transmil_pamoe import transmil_pmoe
from models.models_demo.model_longvit_pamoe import longvit_pmoe

def get_model(args):
    print('\nInit Model...')
    print('args.model_type', args.model_type)


    if args.model_type.lower() in {'transmil_pamoe', 'pamoe_mlp', 'mlp_rtig'}:
        use_expert_interaction_graph = args.use_expert_interaction_graph
        if args.model_type.lower() == 'pamoe_mlp':
            use_expert_interaction_graph = False
        elif args.model_type.lower() == 'mlp_rtig':
            use_expert_interaction_graph = True
        model = transmil_pmoe(n_classes=args.num_classes,
                              capacity_factor=args.capacity_factor,
                              num_expert_proto=args.num_expert_proto,
                              num_expert_extra=args.num_expert_extra,
                              prototype_pth=getattr(args, 'prototype_path', f'{args.proto_fold}/{args.project_name}.pt'),
                              expert_types=args.expert_types,
                              expert_type_proto=args.expert_type_proto,
                              expert_type_extra=args.expert_type_extra,
                              expert_ffn_mults=args.expert_ffn_mults,
                              mamba_d_state=args.mamba_d_state,
                              mamba_d_conv=args.mamba_d_conv,
                              mamba_expand=args.mamba_expand,
                              mamba_dropout=args.mamba_dropout,
                              mamba_d_states=args.mamba_d_states,
                              mamba_d_convs=args.mamba_d_convs,
                              mamba_expands=args.mamba_expands,
                              mamba_depths=args.mamba_depths,
                              mamba_orders=args.mamba_orders,
                              routing_tau=args.routing_tau,
                              router_spatial_lambda=args.router_spatial_lambda,
                              router_spatial_k=args.router_spatial_k,
                              router_spatial_feature_aware=args.router_spatial_feature_aware,
                              router_spatial_coord_sigma=args.router_spatial_coord_sigma,
                              router_spatial_feat_sigma=args.router_spatial_feat_sigma,
                              router_reliability_lambda=args.router_reliability_lambda,
                              router_reliability_margin=args.router_reliability_margin,
                              router_reliability_mode=args.router_reliability_mode,
                              router_entropy_lambda=args.router_entropy_lambda,
                              router_entropy_target=args.router_entropy_target,
                              use_expert_interaction_graph=use_expert_interaction_graph,
                              expert_graph_num_heads=args.expert_graph_num_heads,
                              expert_graph_num_layers=args.expert_graph_num_layers,
                              expert_graph_dropout=args.expert_graph_dropout,
                              expert_graph_ffn_ratio=args.expert_graph_ffn_ratio,
                              expert_graph_beta_init=args.expert_graph_beta_init,
                              expert_graph_gamma_init=args.expert_graph_gamma_init,
                              expert_graph_pooling=args.expert_graph_pooling,
                              expert_graph_detach_adjacency=args.expert_graph_detach_adjacency,
                              expert_graph_use_route_bias=args.expert_graph_use_route_bias,
                              expert_graph_use_identity_embedding=args.expert_graph_use_identity_embedding,
                              expert_graph_adjacency_mode=args.expert_graph_adjacency_mode,
                              expert_graph_hard_adjacency_mask=args.expert_graph_hard_adjacency_mask,
                              expert_graph_shuffle_adjacency=args.expert_graph_shuffle_adjacency
                              )
    elif args.model_type.lower() == 'longvit_pamoe':
        model = longvit_pmoe(
            n_classes=args.num_classes,
            input_dim=args.input_dim,
            embed_dim=args.embed_dim,
            layer_type=args.layer_type,
            num_heads=args.num_heads,
            ff_dim_mult=args.ff_dim_mult,
            dropout=args.dropout,
            longvit_block_size=args.longvit_block_size,
            longvit_num_landmarks=args.longvit_num_landmarks,
            longvit_global_weight=args.longvit_global_weight,
            longvit_use_coord_pos=args.longvit_use_coord_pos,
            capacity_factor=args.capacity_factor,
            num_expert_proto=args.num_expert_proto,
            num_expert_extra=args.num_expert_extra,
            prototype_pth=getattr(args, 'prototype_path', f'{args.proto_fold}/{args.project_name}.pt'),
            drop_zeros=args.drop_zeros,
            pamoe_use_residual=args.pamoe_use_residual,
            expert_types=args.expert_types,
            expert_type_proto=args.expert_type_proto,
            expert_type_extra=args.expert_type_extra,
            expert_ffn_mults=args.expert_ffn_mults,
            mamba_d_state=args.mamba_d_state,
            mamba_d_conv=args.mamba_d_conv,
            mamba_expand=args.mamba_expand,
            mamba_dropout=args.mamba_dropout,
            mamba_d_states=args.mamba_d_states,
            mamba_d_convs=args.mamba_d_convs,
            mamba_expands=args.mamba_expands,
            mamba_depths=args.mamba_depths,
            mamba_orders=args.mamba_orders,
            routing_tau=args.routing_tau,
        )
    elif args.model_type.lower() == 'transformer_pamoe':
        model = TransformerEncoder(
            n_classes=args.num_classes,
            layer_type=args.layer_type,
            input_dim=args.input_dim,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            ff_dim_mult=args.ff_dim_mult,
            dropout=args.dropout,
            use_cls_token=args.use_cls_token,

            num_expert_proto=args.num_expert_proto,
            num_expert_extra=args.num_expert_extra,
            prototype_pth=getattr(args, 'prototype_path', f'{args.proto_fold}/{args.project_name}.pt'),
            capacity_factor=args.capacity_factor,
            drop_zeros=args.drop_zeros,
            pamoe_use_residual=args.pamoe_use_residual,
            expert_types=args.expert_types,
            expert_type_proto=args.expert_type_proto,
            expert_type_extra=args.expert_type_extra,
            expert_ffn_mults=args.expert_ffn_mults,
            mamba_d_state=args.mamba_d_state,
            mamba_d_conv=args.mamba_d_conv,
            mamba_expand=args.mamba_expand,
            mamba_dropout=args.mamba_dropout,
            mamba_d_states=args.mamba_d_states,
            mamba_d_convs=args.mamba_d_convs,
            mamba_expands=args.mamba_expands,
            mamba_depths=args.mamba_depths,
            mamba_orders=args.mamba_orders,
            routing_tau=args.routing_tau
        )

    else:
        raise NotImplementedError

    # print(model)
    print('Done', flush=True)
    return model


def set_requires_grad(nets, requires_grad=False):
    """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
    Parameters:
        nets (network list)   -- a list of networks
        requires_grad (bool)  -- whether the networks require gradients or not
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad


class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = get_grad_norm_(parameters)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norm = None
        return norm

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)


def get_grad_norm_(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == inf:
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]),
                                norm_type)
    return total_norm
