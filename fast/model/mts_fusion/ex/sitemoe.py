import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class StationEncoder(nn.Module):
    """站点特征编码器：可学习 embedding + optional meta projection"""

    def __init__(self, num_nodes, embed_dim=64, meta_dim=0, dropout=0.1):
        super().__init__()
        self.num_nodes = num_nodes
        self.embed_dim = embed_dim
        self.station_embed = nn.Parameter(torch.randn(num_nodes, embed_dim) * 0.01)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        if meta_dim > 0:
            self.meta_proj = nn.Sequential(
                nn.Linear(meta_dim, embed_dim),
                nn.ReLU(),
                nn.LayerNorm(embed_dim)
            )
        else:
            self.meta_proj = None

    def forward(self, station_ids, station_meta=None):
        # station_ids: [B] or [B,T] or [B,T,1]
        if station_ids.dim() == 3:
            station_ids = station_ids.squeeze(-1)
        if station_ids.dim() == 2:
            # assume same station across time: take first col as id
            station_ids = station_ids[:, 0]

        station_ids = station_ids.long()
        embed = F.embedding(station_ids, self.station_embed)  # [B, embed_dim]
        embed = self.norm(embed)
        if self.meta_proj is not None and station_meta is not None:
            meta_feat = self.meta_proj(station_meta)
            embed = embed + meta_feat
        embed = self.dropout(embed)
        return embed  # [B, embed_dim]


class ExpertNetwork(nn.Module):
    """单个专家网络（时间独立的点-wise MLP）"""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class TemporalConvPath(nn.Module):
    """轻量的时间卷积路径（TCN-like）- 捕捉局部与多尺度时序特征，并支持时间维度投影"""

    def __init__(self, in_vars, out_vars, input_window_size, output_window_size, kernel_size=3, dilations=(1, 2, 4)):
        super().__init__()
        layers = []
        ch = max(in_vars, out_vars)
        for d in dilations:
            layers.append(nn.Conv1d(in_vars, ch, kernel_size, padding=d * (kernel_size - 1) // 2, dilation=d))
            layers.append(nn.ReLU())
            in_vars = ch
        layers.append(nn.Conv1d(in_vars, out_vars, 1))
        self.net = nn.Sequential(*layers)

        if input_window_size != output_window_size:
            self.time_proj = nn.Linear(input_window_size, output_window_size)
        else:
            self.time_proj = None

    def forward(self, x):
        # x: [B, T, V] -> conv1d expects [B, V, T]
        x = x.transpose(1, 2)
        out = self.net(x)  # [B, out_vars, T_in]

        if self.time_proj is not None:
            out = self.time_proj(out)  # 线性层作用于最后一个维度 T_in -> T_out

        return out.transpose(1, 2)  # [B, T_out, out_vars]


class MixtureOfExperts(nn.Module):
    """改进版 MoE：修复时间投影、门控更稳定、返回门控熵(用于多样性正则)"""

    def __init__(self, num_experts, input_dim, hidden_dim, output_dim,
                 station_embed_dim, input_window_size, output_window_size, dropout=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_window_size = input_window_size
        self.output_window_size = output_window_size

        self.experts = nn.ModuleList([
            ExpertNetwork(input_dim, hidden_dim, output_dim, dropout=dropout)
            for _ in range(num_experts)
        ])

        # 若需要改变时间长度，用线性投影（应用于 [B, D, T_in] 的最后维度）
        if input_window_size != output_window_size:
            self.time_proj = nn.Linear(input_window_size, output_window_size)
        else:
            self.time_proj = None

        # 门控网络：station_embed 与 输入统计共同决定
        self.gate = nn.Sequential(
            nn.Linear(station_embed_dim + 2 * input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, x, station_embed):
        """
        x: [B, T, D_in]
        station_embed: [B, embed_dim]
        returns:
            output: [B, T_out, output_dim]
            gate_probs: [B, num_experts]
            gate_entropy: [B]
        """
        B, T, D = x.shape
        # compute gate input from station + summary stat of x (mean & std)
        x_mean = x.mean(dim=1)
        x_std = x.std(dim=1).clamp(min=1e-6)
        gate_input = torch.cat([station_embed, x_mean, x_std], dim=-1)  # [B, ..]
        logits = self.gate(gate_input)  # [B, num_experts]
        gate_probs = F.softmax(logits, dim=-1)  # [B, num_experts]
        gate_entropy = -torch.sum(gate_probs * torch.log(gate_probs + 1e-12), dim=-1)

        # apply experts per time step
        # flatten time and batch for point-wise MLPs
        x_flat = x.reshape(B * T, D)
        expert_outs = []
        for expert in self.experts:
            out = expert(x_flat).reshape(B, T, -1)  # [B, T, out_dim]
            expert_outs.append(out)
        expert_outs = torch.stack(expert_outs, dim=1)  # [B, num_experts, T, out_dim]

        # weight by gate_probs
        g = gate_probs.unsqueeze(-1).unsqueeze(-1)  # [B, num_experts,1,1]
        out = (expert_outs * g).sum(dim=1)  # [B, T, out_dim]

        if self.time_proj is not None:
            # out: [B, T_in, Dout] -> transpose to [B, Dout, T_in] -> project -> [B, Dout, T_out] -> transpose back
            out = out.transpose(1, 2)  # [B, Dout, T_in]
            out = self.time_proj(out)  # nn.Linear maps last dim T_in->T_out
            out = out.transpose(1, 2)  # [B, T_out, Dout]

        return out, gate_probs, gate_entropy


class DynamicRoutingLayer(nn.Module):
    """路由层：给定若干路径，基于 station_embed 学习加权融合"""

    def __init__(self, num_paths, station_embed_dim, hidden_dim=64):
        super().__init__()
        self.num_paths = num_paths
        self.router = nn.Sequential(
            nn.Linear(station_embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_paths)
        )

    def forward(self, paths, station_embed):
        """
        paths: list of tensors [B, T, D] (长度 num_paths)
        station_embed: [B, embed_dim]
        returns:
            out: [B, T, D]
            weights: [B, num_paths]
        """
        B = station_embed.shape[0]
        logits = self.router(station_embed)  # [B, num_paths]
        weights = F.softmax(logits, dim=-1)  # [B, num_paths]

        stacked = torch.stack(paths, dim=1)  # [B, num_paths, T, D]
        w = weights.unsqueeze(-1).unsqueeze(-1)  # [B, num_paths,1,1]
        out = (stacked * w).sum(dim=1)
        return out, weights


class ContrastiveNTXent(nn.Module):
    """NT-Xent 对比损失（返回可微张量），支持温度"""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeds, ids):
        """
        embeds: [B, D] (already projected/normalized)
        ids: [B] integer station ids
        """
        z = F.normalize(embeds, dim=-1)
        sim = torch.matmul(z, z.T) / self.temperature  # [B, B]
        B = z.shape[0]
        # mask positives (same id but exclude self)
        ids = ids.view(-1)
        mask_pos = (ids.unsqueeze(0) == ids.unsqueeze(1)).float()
        mask_self = torch.eye(B, device=ids.device)
        mask_pos = mask_pos - mask_self  # zero diagonal
        # logits for cross entropy: for each i, positives are many; treat as multi-positive
        exp_sim = torch.exp(sim) * (1 - mask_self)
        denom = exp_sim.sum(dim=1, keepdim=True) + 1e-12
        # positive sum
        pos_sum = (torch.exp(sim) * mask_pos).sum(dim=1)
        # loss = -log(pos_sum / denom)
        loss = -torch.log(pos_sum.clamp(min=1e-12) / denom.squeeze(-1))
        return loss.mean()


class FiLMAdapter(nn.Module):
    """使用站点嵌入生成 scale & shift（FiLM），对 out 做可学习的仿射变换"""

    def __init__(self, embed_dim, target_dim):
        super().__init__()
        self.scale = nn.Linear(embed_dim, target_dim)
        self.shift = nn.Linear(embed_dim, target_dim)

    def forward(self, x, station_embed):
        # x: [B, T, D], station_embed: [B, embed_dim]
        s = self.scale(station_embed).unsqueeze(1)  # [B,1,D]
        b = self.shift(station_embed).unsqueeze(1)
        return x * (1 + s) + b


class SiteMoE(nn.Module):
    """SiteMoE 主模型：集成 MoE、对比学习、动态路由、时间卷积路径 和 FiLM adapter"""

    def __init__(self,
                 input_window_size=24, input_vars=1,
                 output_window_size=24, output_vars=1,
                 ex_vars=4,
                 num_nodes=14,
                 # graph_data=None,
                 num_experts=10,
                 station_embed_dim=16,
                 use_contrastive=True,
                 use_moe=True,
                 use_dynamic_routing=True,
                 return_aux=True):
        super().__init__()

        self.input_window_size = input_window_size
        self.output_window_size = output_window_size
        self.input_vars = input_vars
        self.output_vars = output_vars
        self.ex_vars = ex_vars - 1  # assuming ex[...,0] is station id

        self.use_contrastive = use_contrastive
        self.use_moe = use_moe
        self.use_dynamic_routing = use_dynamic_routing
        self.return_aux = return_aux

        # self.num_nodes = len((graph_data or {}).get('plant_idx_map', {}))
        self.num_nodes = num_nodes

        # station encoder
        self.station_encoder = StationEncoder(self.num_nodes, station_embed_dim)

        # optional graph weights (kept from original, but small)
        # graph_output_vars = max(64, output_vars)
        # self.weight_graph = nn.Parameter(torch.randn(self.input_window_size, graph_output_vars, self.output_window_size) * 0.01)
        # self.graph_decoder = nn.Linear(graph_output_vars, self.output_vars)

        # MoE blocks: for raw inputs and exogenous
        if self.use_moe:
            self.moe_ar = MixtureOfExperts(
                num_experts=num_experts,
                input_dim=self.input_vars,
                hidden_dim=128,
                output_dim=self.output_vars,
                station_embed_dim=station_embed_dim,
                input_window_size=self.input_window_size,
                output_window_size=self.output_window_size
            )
            self.moe_ex = MixtureOfExperts(
                num_experts=num_experts,
                input_dim=self.ex_vars,
                hidden_dim=128,
                output_dim=self.output_vars,
                station_embed_dim=station_embed_dim,
                input_window_size=self.input_window_size,
                output_window_size=self.output_window_size
            )

        # temporal conv path
        self.temporal_path = TemporalConvPath(
            in_vars=self.input_vars,
            out_vars=self.output_vars,
            input_window_size=self.input_window_size,
            output_window_size=self.output_window_size
        )

        # routing / fusion
        if self.use_dynamic_routing:
            # paths: [moe_ar_out, moe_ex_out, temporal_path_out]
            self.dynamic_router = DynamicRoutingLayer(num_paths=3 if self.use_moe else 2,
                                                      station_embed_dim=station_embed_dim)
        else:
            num_paths = 3 if self.use_moe else 2
            self.fusion_weights = nn.Parameter(torch.ones(num_paths) / num_paths)

        # contrastive
        if self.use_contrastive:
            self.contrastive_head = nn.Sequential(
                nn.Linear(station_embed_dim, station_embed_dim),
                nn.ReLU(),
                nn.Linear(station_embed_dim, station_embed_dim)
            )
            self.contrastive_module = ContrastiveNTXent(temperature=0.07)

        # FiLM adapter instead of per-node heavy ModuleList
        self.adapter = FiLMAdapter(station_embed_dim, self.output_vars)

        # small output refinement
        self.refine = nn.Sequential(
            nn.Linear(self.output_vars, 32),
            nn.ReLU(),
            nn.Linear(32, self.output_vars)
        )

        # losses and weights (tensors to allow autograd/hyperparam tuning)
        self.contrastive_weight = nn.Parameter(torch.tensor(1.0))
        self.diversity_weight = nn.Parameter(torch.tensor(0.1))

        # aux storage for inspection
        self.aux = None

    def forward(self, x, ex):
        """
        x: [B, T_in, input_vars]
        ex: [B, T_in, ex_vars] where ex[..., 0] is station_id
        returns:
            out: [B, T_out, output_vars]
        """
        station_ids = ex[..., 0:1]  # [B, T, 1]
        ex_vars = ex[..., 1:]  # [B, T, ex_vars-1]

        station_embed = self.station_encoder(station_ids)  # [B, embed_dim]

        paths = []
        expert_gates = {}
        gate_entropies = {}

        # MoE outputs
        if self.use_moe:
            moe_ar_out, moe_ar_gate, moe_ar_entropy = self.moe_ar(x, station_embed)
            moe_ex_out, moe_ex_gate, moe_ex_entropy = self.moe_ex(ex_vars, station_embed)
            paths.extend([moe_ar_out, moe_ex_out])
            expert_gates = {'ar': moe_ar_gate, 'ex': moe_ex_gate}
            gate_entropies = {'ar': moe_ar_entropy, 'ex': moe_ex_entropy}

        # temporal conv path (projects in_vars->out_vars and T_in -> T_in)
        temp_out = self.temporal_path(x)  # [B, T_in, out_vars]
        paths.append(temp_out)

        # adapt shapes: if any path has T_in but model expects T_out, handle in MoE already
        # dynamic routing or static fusion
        routing_weights = None
        if self.use_dynamic_routing:
            out, routing_weights = self.dynamic_router(paths, station_embed)
        else:
            w = F.softmax(self.fusion_weights, dim=0)
            stacked = torch.stack(paths, dim=0)  # [num_paths, B, T, D]
            out = (stacked * w.view(-1, 1, 1, 1)).sum(dim=0)

        # ensure output has desired output_window_size (if some paths are T_in)
        if out.shape[1] != self.output_window_size:
            # simple interpolation along time (could be replaced by learnable proj)
            out = F.interpolate(out.permute(0, 2, 1), size=self.output_window_size, mode='linear',
                                align_corners=False).permute(0, 2, 1)

        # FiLM adapter (station-specific light-weight)
        out = self.adapter(out, station_embed)

        # refine
        out = self.refine(out)

        # prepare aux and losses
        contrastive_loss = torch.tensor(0.0, device=out.device)
        diversity_loss = torch.tensor(0.0, device=out.device)

        if self.return_aux:
            aux = {
                'station_embed': station_embed,  # [B, embed_dim]
                'station_ids': station_ids[:, 0, 0].long(),  # [B]
                'routing_weights': routing_weights,  # [B, num_paths] or None
                'expert_gates': expert_gates,
                'gate_entropies': gate_entropies
            }

            if self.use_contrastive:
                proj = self.contrastive_head(station_embed)  # [B, dim]
                contrastive_loss = self.contrastive_module(proj, aux['station_ids'])

            # diversity: encourage high entropy in gates across batch (or between experts)
            if self.use_moe:
                # entropy encourage (maximize gate entropy -> minimize negative entropy)
                ent_sum = 0.0
                for k, g in expert_gates.items():
                    ent = -torch.sum(g * torch.log(g + 1e-12), dim=-1).mean()
                    ent_sum = ent_sum + ent
                diversity_loss = -ent_sum  # negative because we want to maximize entropy -> minimize -entropy


            self.aux = aux
            # weighted combined self-aware loss (tensor)
            self.self_aware_loss = self.contrastive_weight * contrastive_loss + self.diversity_weight * diversity_loss
            # also expose raw components
            self.contrastive_loss = contrastive_loss
            self.diversity_loss = diversity_loss
        else:
            self.aux = None
            self.self_aware_loss = torch.tensor(0.0, device=out.device)
            self.contrastive_loss = torch.tensor(0.0, device=out.device)
            self.diversity_loss = torch.tensor(0.0, device=out.device)

        return out
