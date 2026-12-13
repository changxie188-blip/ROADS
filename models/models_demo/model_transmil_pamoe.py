import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from nystrom_attention import NystromAttention
from models.pamoe_layers.pamoe_utils import drop_patch_cal_ce, get_x_cos_similarity, FeedForwardNetwork

from models.pamoe_layers.pamoe import PAMoE
from models.pamoe_layers.expert_graph import RoutingInducedExpertGraph
# from models.pamoe_layers.pamoe1 import PAMoE
# from models.pamoe_layers.pamoe2 import PAMoE
# from models.pamoe_layers.pamoe_crossbatch import PAMoE

class TransLayer(nn.Module):
    def __init__(self, norm_layer=nn.LayerNorm,
                 dim=512,
                 attn_dropout=0.1,

                 # PAMoE settings
                 use_pamoe=False,
                 capacity_factor=1.0,
                 num_expert_proto=4,
                 num_expert_extra=2,
                 expert_types=None,
                 expert_type_proto='mlp',
                 expert_type_extra='mlp',
                 expert_ffn_mults=None,
                 mamba_d_state=16,
                 mamba_d_conv=4,
                 mamba_expand=2,
                 mamba_dropout=0.0,
                 mamba_d_states=None,
                 mamba_d_convs=None,
                 mamba_expands=None,
                 mamba_depths=None,
                 mamba_orders=None,
                 routing_tau=1.0,
                 return_expert_info=False,
                 ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.use_pamoe = use_pamoe
        self.return_expert_info = bool(return_expert_info)

        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // 8,
            heads=8,
            num_landmarks=dim // 2,  # number of landmarks
            pinv_iterations=6,
            # number of moore-penrose iterations for approximating pinverse. 6 was recommended by the paper
            residual=True,
            # whether to do an extra residual with the value or not. supposedly faster convergence if turned on
            dropout=attn_dropout
        )

        if self.use_pamoe:
            self.ffn = PAMoE(
                dim=dim,
                num_expert_proto=num_expert_proto,
                num_expert_extra=num_expert_extra,
                capacity_factor=capacity_factor,
                expert_types=expert_types,
                expert_type_proto=expert_type_proto,
                expert_type_extra=expert_type_extra,
                expert_ffn_mults=expert_ffn_mults,
                mamba_d_state=mamba_d_state,
                mamba_d_conv=mamba_d_conv,
                mamba_expand=mamba_expand,
                mamba_dropout=mamba_dropout,
                mamba_d_states=mamba_d_states,
                mamba_d_convs=mamba_d_convs,
                mamba_expands=mamba_expands,
                mamba_depths=mamba_depths,
                mamba_orders=mamba_orders,
                routing_tau=routing_tau,
            )
            self.cls_ffn = FeedForwardNetwork(
                dim,
                dim * 2,
                activation_fn='gelu',
                dropout=0.2,
                layernorm_eps=1e-5,
                subln=True,
            )
        else:
            self.ffn = FeedForwardNetwork(
                dim,
                dim * 2,
                activation_fn='gelu',
                dropout=0.2,
                layernorm_eps=1e-5,
                subln=True,
            )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))

        x = self.norm2(x)
        if self.use_pamoe:
            class_token = x[:, 0:1, :]  # extract class token
            x = x[:, 1:, :]  # Exclude the class token
            class_token = self.cls_ffn(class_token)
            if self.return_expert_info:
                x, gate_pamoe, expert_info = self.ffn(x, return_expert_info=True)
            else:
                x, gate_pamoe = self.ffn(x)
                expert_info = None
            x = torch.cat([class_token, x], dim=1)
        else:
            x = x + self.ffn(x)
            gate_pamoe = None
            expert_info = None

        return x, gate_pamoe, expert_info


class PPEG(nn.Module):
    def __init__(self, dim=512):
        super(PPEG, self).__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)

    def forward(self, x, H, W):
        B, _, C = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).view(B, C, H, W)
        x = self.proj(cnn_feat) + cnn_feat + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat((cls_token.unsqueeze(1), x), dim=1)
        return x


class transmil_pmoe(nn.Module):
    def __init__(self, n_classes,
                 capacity_factor=1.0,
                 num_expert_proto=4,
                 num_expert_extra=2,
                 prototype_pth='./prototypes/BRCA.pt',
                 expert_types=None,
                 expert_type_proto='mlp',
                 expert_type_extra='mlp',
                 expert_ffn_mults=None,
                 mamba_d_state=16,
                 mamba_d_conv=4,
                 mamba_expand=2,
                 mamba_dropout=0.0,
                 mamba_d_states=None,
                 mamba_d_convs=None,
                 mamba_expands=None,
                 mamba_depths=None,
                 mamba_orders=None,
                 routing_tau=1.0,
                 router_spatial_lambda=0.0,
                 router_spatial_k=4,
                 router_spatial_feature_aware=True,
                 router_spatial_coord_sigma=1.0,
                 router_spatial_feat_sigma=1.0,
                 router_reliability_lambda=0.0,
                 router_reliability_margin=0.2,
                 router_reliability_mode='confidence_weight',
                 router_entropy_lambda=0.0,
                 router_entropy_target=1.2,
                 use_expert_interaction_graph=False,
                 expert_graph_num_heads=2,
                 expert_graph_num_layers=1,
                 expert_graph_dropout=0.1,
                 expert_graph_ffn_ratio=2.0,
                 expert_graph_beta_init=1.0,
                 expert_graph_gamma_init=0.1,
                 expert_graph_pooling='attention',
                 expert_graph_detach_adjacency=False,
                 expert_graph_use_route_bias=True,
                 expert_graph_use_identity_embedding=True,
                 expert_graph_adjacency_mode='route',
                 expert_graph_hard_adjacency_mask=False,
                 expert_graph_shuffle_adjacency=False
                 ):
        super(transmil_pmoe, self).__init__()

        self.pos_layer = PPEG(dim=512)
        self._fc1 = nn.Sequential(nn.Linear(1024, 512), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, 512))
        self.n_classes = n_classes
        self.slide_embedding_dim = 512
        self.use_expert_interaction_graph = bool(use_expert_interaction_graph)
        self.num_experts = num_expert_proto + num_expert_extra
        self.layer1 = TransLayer(dim=512, use_pamoe=True, capacity_factor=capacity_factor,
                                 num_expert_proto=num_expert_proto,
                                 num_expert_extra=num_expert_extra,
                                 expert_types=expert_types,
                                 expert_type_proto=expert_type_proto,
                                 expert_type_extra=expert_type_extra,
                                 expert_ffn_mults=expert_ffn_mults,
                                 mamba_d_state=mamba_d_state,
                                 mamba_d_conv=mamba_d_conv,
                                 mamba_expand=mamba_expand,
                                 mamba_dropout=mamba_dropout,
                                 mamba_d_states=mamba_d_states,
                                 mamba_d_convs=mamba_d_convs,
                                 mamba_expands=mamba_expands,
                                 mamba_depths=mamba_depths,
                                 mamba_orders=mamba_orders,
                                 routing_tau=routing_tau,
                                 return_expert_info=self.use_expert_interaction_graph)
        self.layer2 = TransLayer(dim=512, use_pamoe=False)
        self.norm = nn.LayerNorm(512)

        if self.use_expert_interaction_graph:
            self.expert_graph = RoutingInducedExpertGraph(
                hidden_dim=512,
                num_experts=self.num_experts,
                num_heads=expert_graph_num_heads,
                dropout=expert_graph_dropout,
                beta_init=expert_graph_beta_init,
                num_layers=expert_graph_num_layers,
                ffn_ratio=expert_graph_ffn_ratio,
                pooling=expert_graph_pooling,
                use_route_bias=expert_graph_use_route_bias,
                use_identity_embedding=expert_graph_use_identity_embedding,
                adjacency_mode=expert_graph_adjacency_mode,
                hard_adjacency_mask=expert_graph_hard_adjacency_mask,
                detach_adjacency=expert_graph_detach_adjacency,
                shuffle_adjacency=expert_graph_shuffle_adjacency,
            )
            self.graph_projection = nn.Linear(512, 512)
            self.graph_fusion_norm = nn.LayerNorm(512)
            self.graph_gamma = nn.Parameter(torch.tensor(float(expert_graph_gamma_init)))
        else:
            self.expert_graph = None
            self.graph_projection = None
            self.graph_fusion_norm = None
            self.graph_gamma = None

        self._fc2 = nn.Linear(512, self.n_classes)
        # self._fc2 = nn.Linear(512, 1)

        self.proto_types = torch.load(prototype_pth, map_location='cpu')
        self.num_experts_w_super = num_expert_proto
        self.routing_tau = float(routing_tau)
        self.router_spatial_lambda = float(router_spatial_lambda)
        self.router_spatial_k = int(router_spatial_k)
        self.router_spatial_feature_aware = bool(router_spatial_feature_aware)
        self.router_spatial_coord_sigma = float(router_spatial_coord_sigma)
        self.router_spatial_feat_sigma = float(router_spatial_feat_sigma)
        self.router_reliability_lambda = float(router_reliability_lambda)
        self.router_reliability_margin = float(router_reliability_margin)
        self.router_reliability_mode = str(router_reliability_mode)
        self.router_entropy_lambda = float(router_entropy_lambda)
        self.router_entropy_target = float(router_entropy_target)

    def _router_probs(self, gate_logits):
        return F.softmax(gate_logits / self.routing_tau, dim=-1).clamp_min(1e-8)

    def _router_entropy_loss(self, gate_logits, coords):
        if self.router_entropy_lambda <= 0 or gate_logits is None:
            return None
        probs = self._router_probs(gate_logits)
        if coords is not None and probs.shape[1] != coords.shape[1]:
            min_len = min(probs.shape[1], coords.shape[1])
            probs = probs[:, :min_len]
            coords = coords[:, :min_len]
        entropy = -(probs * probs.log()).sum(dim=-1)
        if coords is not None:
            valid = (coords >= 0).all(dim=-1)
            if valid.any():
                entropy = entropy[valid]
        return self.router_entropy_lambda * torch.abs(entropy.mean() - self.router_entropy_target)

    def _router_reliability_loss(self, gate_logits, coords):
        if self.router_reliability_lambda <= 0 or gate_logits is None:
            return None
        if coords is not None and gate_logits.shape[1] != coords.shape[1]:
            min_len = min(gate_logits.shape[1], coords.shape[1])
            gate_logits = gate_logits[:, :min_len]
            coords = coords[:, :min_len]
        probs = self._router_probs(gate_logits)
        if probs.shape[-1] < 2:
            return probs.new_tensor(0.0)
        top2 = torch.topk(probs, k=2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]
        if self.router_reliability_mode == 'margin':
            loss = F.relu(self.router_reliability_margin - margin)
        elif self.router_reliability_mode == 'confidence_weight':
            confidence = top2[..., 0].detach()
            loss = confidence * F.relu(self.router_reliability_margin - margin)
        else:
            raise ValueError(f'Unsupported router_reliability_mode: {self.router_reliability_mode}')
        if coords is not None:
            valid = (coords >= 0).all(dim=-1)
            if valid.any():
                loss = loss[valid]
        loss = loss.mean()
        return self.router_reliability_lambda * loss

    def _router_spatial_loss(self, gate_logits, coords, features):
        if self.router_spatial_lambda <= 0 or gate_logits is None or coords is None:
            return None
        if gate_logits.shape[1] != coords.shape[1]:
            min_len = min(gate_logits.shape[1], coords.shape[1])
            gate_logits = gate_logits[:, :min_len]
            coords = coords[:, :min_len]
            if features is not None:
                features = features[:, :min_len]
        if features is not None and features.shape[1] != gate_logits.shape[1]:
            min_len = min(gate_logits.shape[1], features.shape[1])
            gate_logits = gate_logits[:, :min_len]
            coords = coords[:, :min_len]
            features = features[:, :min_len]
        probs = self._router_probs(gate_logits)
        coords = coords.float()
        features = features.float() if features is not None else None
        valid = (coords >= 0).all(dim=-1)
        losses = []
        for b_idx in range(probs.shape[0]):
            valid_idx = torch.where(valid[b_idx])[0]
            if valid_idx.numel() <= 1:
                continue
            k = min(self.router_spatial_k, valid_idx.numel() - 1)
            if k <= 0:
                continue
            cur_coords = coords[b_idx, valid_idx]
            cur_probs = probs[b_idx, valid_idx]
            cur_features = features[b_idx, valid_idx] if features is not None else None
            dist = torch.cdist(cur_coords, cur_coords, p=2)
            dist.fill_diagonal_(float("inf"))
            knn_idx = torch.topk(dist, k=k, largest=False, dim=1).indices
            p_i = cur_probs.unsqueeze(1).expand(-1, k, -1)
            p_j = cur_probs[knn_idx]
            coord_dist = torch.gather(dist, 1, knn_idx)
            coord_scale = coord_dist[torch.isfinite(coord_dist)].median().detach().clamp_min(1.0)
            coord_sigma = self.router_spatial_coord_sigma if self.router_spatial_coord_sigma > 0 else 1.0
            weights = torch.exp(-coord_dist / (coord_scale * coord_sigma).clamp_min(1e-6))
            if self.router_spatial_feature_aware and cur_features is not None:
                norm_features = F.normalize(cur_features, dim=-1)
                feat_dist = torch.cdist(norm_features, norm_features, p=2)
                feat_knn_dist = torch.gather(feat_dist, 1, knn_idx)
                feat_scale = feat_knn_dist.median().detach().clamp_min(1e-6)
                feat_sigma = self.router_spatial_feat_sigma if self.router_spatial_feat_sigma > 0 else 1.0
                weights = weights * torch.exp(-feat_knn_dist / (feat_scale * feat_sigma).clamp_min(1e-6))
            prob_dist = (p_i - p_j).pow(2).sum(dim=-1)
            losses.append((weights * prob_dist).sum() / weights.sum().clamp_min(1e-6))
        if not losses:
            return probs.new_tensor(0.0)
        return self.router_spatial_lambda * torch.stack(losses).mean()

    def _router_regularization_loss(self, gate_logits_list, coords, features):
        losses = []
        for gate_logits in gate_logits_list:
            spatial = self._router_spatial_loss(gate_logits, coords, features)
            reliability = self._router_reliability_loss(gate_logits, coords)
            entropy = self._router_entropy_loss(gate_logits, coords)
            if spatial is not None:
                losses.append(spatial)
            if reliability is not None:
                losses.append(reliability)
            if entropy is not None:
                losses.append(entropy)
        if not losses:
            return None
        return torch.stack(losses).sum()

    def forward(self, x, **kwargs):

        pamoe_loss_list = []
        coords = kwargs.get('coords', None)

        h = x
        # h = kwargs['x'].float()  # [B, n, 1024]

        h = self._fc1(h)  # [B, n, 512]

        # ---->pad
        H = h.shape[1]
        _H, _W = int(np.ceil(np.sqrt(H))), int(np.ceil(np.sqrt(H)))
        add_length = _H * _W - H
        h = torch.cat([h, h[:, :add_length, :]], dim=1)  # [B, N, 512]

        # ---->cls_token
        B = h.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1).to(h.device)
        h = torch.cat((cls_tokens, h), dim=1)

        x2 = x.clone().detach()
        x2 = torch.cat([x2, x2[:, :add_length, :]], dim=1)
        if coords is not None:
            coords = torch.cat([coords, coords[:, :add_length, :]], dim=1)
        similarity_scores = get_x_cos_similarity(x2, self.num_experts_w_super, self.proto_types)

        # ---->Translayer x1
        h, gate_pamoe1, expert_info1 = self.layer1(h)  # [B, N, 512]
        pamoe_loss, h, similarity_scores = drop_patch_cal_ce(h, similarity_scores, gate_pamoe1,
                                                             self.num_experts_w_super, use_cls_token=True,
                                                             drop_zeros=False)
        pamoe_loss_list.append(pamoe_loss)

        # ---->PPEG
        h = self.pos_layer(h, _H, _W)  # [B, N, 512]

        # ---->Translayer x2
        h, gate_pamoe2, _ = self.layer2(h)  # [B, N, 512]
        pamoe_loss, h, similarity_scores = drop_patch_cal_ce(h, similarity_scores, gate_pamoe2,
                                                             self.num_experts_w_super, use_cls_token=True)
        pamoe_loss_list.append(pamoe_loss)

        # ---->cls_token
        h = self.norm(h)[:, 0]
        graph_aux = None
        if self.use_expert_interaction_graph and expert_info1 is not None:
            graph_slide_feature, graph_diagnostics, graph_logs = self.expert_graph(
                expert_info1['expert_outputs'],
                expert_info1['selected_route_weights'],
                expert_info1['sparse_usage'],
                selected_patch_indices=expert_info1.get('selected_patch_indices'),
                coords=coords,
            )
            graph_projected = self.graph_projection(graph_slide_feature)
            h = self.graph_fusion_norm(h + self.graph_gamma.to(dtype=h.dtype) * graph_projected)
            graph_logs['expert_graph_gamma'] = self.graph_gamma.detach()
            graph_aux = {
                'logs': graph_logs,
                'diagnostics': graph_diagnostics,
            }

        # ---->predict
        logits = self._fc2(h)  # [B, n_classes]

        pamoe_loss_list = [x for x in pamoe_loss_list if x is not None]
        if pamoe_loss_list:
            loss_pamoe = torch.stack(pamoe_loss_list).mean()
        else:
            loss_pamoe = None

        gate_scores = [gate_pamoe1, gate_pamoe2]
        loss_router_reg = self._router_regularization_loss(gate_scores, coords, x2)

        if bool(kwargs.get('return_slide_embedding', False)):
            return {
                'risk': logits,
                'slide_embedding': h,
                'aux': {
                    'gate_scores': gate_scores,
                    'loss_pamoe': loss_pamoe,
                    'loss_router_reg': loss_router_reg,
                    'graph_aux': graph_aux,
                },
            }
        if graph_aux is not None:
            return gate_scores, logits, loss_pamoe, loss_router_reg, graph_aux
        return gate_scores, logits, loss_pamoe, loss_router_reg


if __name__ == "__main__":
    x = torch.randn((3, 1000, 1024)).cuda()  # input instances

    model = transmil_pmoe(n_classes=1, prototype_pth='../../prototypes/COAD.pt', capacity_factor=2).cuda()

    scores, out, ls = model(x)
    print(out)
    print(ls)
