#!/usr/bin/env python
# encoding: utf-8

import torch
import math

import torch.nn as nn
import torch.nn.functional as F

from ...data import InstanceStandardScale

class KANLinear(nn.Module):
    """KAN Linear layer with learnable activation functions."""

    def __init__(self, in_features: int, out_features: int, grid_size: int = 5, spline_order: int = 3):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        # Base linear transformation
        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))

        # Spline weights for learnable activation
        self.spline_weight = nn.Parameter(torch.Tensor(out_features, in_features, grid_size + spline_order))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.spline_weight, a=math.sqrt(5))

    def forward(self, x):
        # Base transformation
        base_output = F.linear(x, self.base_weight)

        # Spline transformation (simplified version)
        spline_output = F.linear(x, self.spline_weight.mean(dim=-1))

        return base_output + spline_output


class KAN(nn.Module):
    """Kolmogorov-Arnold Network."""

    def __init__(self, layers_hidden):
        """
        Args:
            layers_hidden: List of hidden dimensions, e.g., [512, 256, 512]
        """
        super(KAN, self).__init__()
        self.layers = nn.ModuleList()

        for i in range(len(layers_hidden) - 1):
            self.layers.append(KANLinear(layers_hidden[i], layers_hidden[i + 1]))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class PatchEmbedding(nn.Module):
    """Patch embedding layer for time series."""

    def __init__(self, d_model: int, patch_len: int, stride: int, padding: int, dropout: float):
        super(PatchEmbedding, self).__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model

        # Padding layer
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Value embedding
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        n_vars = x.shape[1]

        # Padding
        x = self.padding_patch_layer(x)

        # Patching:  unfold along time dimension
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        # x: (batch_size, n_vars, num_patches, patch_len)

        # Embedding
        x = self.value_embedding(x)
        # x: (batch_size, n_vars, num_patches, d_model)

        return self.dropout(x), n_vars



class Linear_extractor(nn.Module):

    def __init__(self, d_model: int):
        super(Linear_extractor, self).__init__()
        self.linear = nn.Linear(d_model, d_model)
        self.activation = nn.GELU()

    def forward(self, x):

        return self.activation(self.linear(x))

class Expert(nn.Module):
    """Single expert module in Mixture of Experts."""

    def __init__(self, input_dim: int, div: int):
        super(Expert, self).__init__()
        self.network = KAN(layers_hidden=[input_dim, input_dim // div, input_dim])

    def forward(self, x):
        return self.network(x)


class MOE(nn.Module):
    """Mixture of Experts module."""

    def __init__(self, expert_num: int, input_dim: int, div: int):
        super(MOE, self).__init__()
        self.experts = nn.ModuleList()
        self.router = KANLinear(input_dim, expert_num)
        for i in range(expert_num):
            self.experts.append(Expert(input_dim=input_dim, div=div))

    def forward(self, x):
        # Router output:  (B, P, expert_num)
        router_weights = self.router(x).softmax(-1)  # (B, P, N)

        # Get all expert outputs:  (B, P, expert_num, d_model)
        experts_out = torch.stack([expert(x) for expert in self.experts], dim=2)  # (B, P, N, D)

        # Weighted sum: (B, P, D)
        out = torch.einsum('bpn,bpnd->bpd', router_weights, experts_out)

        return out


class TFS(nn.Module):
    """Temporal Feature Synthesis module."""

    def __init__(self, input_dim: int, patch_num: int, dropout: float,
                 expert_num: int, kan_div: int, aggregated_norm: int):
        super(TFS, self).__init__()
        self.expert_num = expert_num
        self.aggregated_norm = aggregated_norm

        self.MLP = nn.Linear(input_dim, input_dim)
        self.extractor_his = Linear_extractor(input_dim)
        self.weight_linear = nn.Linear(input_dim, patch_num)
        self.dropout = nn.Dropout(dropout)
        self.extractor_cur = Linear_extractor(input_dim)
        self.gate = nn.Linear(input_dim, 1)

        if self.aggregated_norm == 1:
            self.norm = nn.LayerNorm(input_dim)

        if expert_num > 0:
            self.moe = MOE(expert_num=expert_num, input_dim=input_dim, div=kan_div)

    def forward(self, x):
        origin = x

        # Determine if we need to reshape
        needs_reshape = len(x.shape) == 4
        if needs_reshape:
            B, N, P, D = x.shape
            x = x.reshape(B * N, P, D)
            origin = origin.reshape(B * N, P, D)

        if self.expert_num > 0:
            x = x - self.moe(x)

        H = self.extractor_his(x)
        weight_current = self.gate(self.extractor_cur(origin)).repeat(1, 1, origin.shape[-1])

        weight = self.weight_linear(H).softmax(dim=-1)
        adj = torch.tril(weight, diagonal=0)
        aggregated = torch.matmul(adj, x)

        H_history = self.dropout(self.MLP(aggregated))
        H_current = self.dropout(weight_current) * x

        if self.aggregated_norm == 1:
            out = self.norm(H_history + H_current)
        else:
            out = H_history + H_current

        # Reshape back if needed
        if needs_reshape:
            out = out.reshape(B, N, P, D)
            x = x.reshape(B, N, P, D)

        return out, x


class Attention(nn.Module):
    """Multi-head self-attention module."""

    def __init__(self, d_model: int, heads: int, dropout: float = 0.1):
        super(Attention, self).__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Handle 4D input
        needs_reshape = len(x.shape) == 4
        if needs_reshape:
            B, N, S, D = x.shape
            x = x.reshape(B * N, S, D)

        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = x + self.dropout(attn_output)
        x = self.norm(x)

        # Reshape back if needed
        if needs_reshape:
            x = x.reshape(B, N, S, D)

        return x


class Predict(nn.Module):
    """Prediction head."""

    def __init__(self, nf: int, target_window: int, dropout: float = 0):
        super(Predict, self).__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class DTAF(nn.Module):
    """
        DTAF: Dual-branch Modeling with Temporal Fusion and Frequency Differencing

        Title: Towards Non-Stationary Time Series Forecasting with Temporal Stabilization and Frequency Differencing

        AAAI2026 Junkai Lu, Peng Chen, Chenjuan Guo, Yang Shu, Meng Wang, Bin Yang

        url: https://arxiv.org/pdf/2511.08229
        Author provided code: https://github.com/decisionintelligence/DTAF

        :param input_window_size: The length of the input sequence (seq_len).
        :param input_vars: The number of input variables (number of features/channels).
        :param output_window_size: The length of the prediction sequence (pred_len).
        :param d_model: The dimension/hidden size of the model (default: 512).
        :param patch_len: The length of each patch (default: 16).
        :param stride: The stride for patching (default: 8).
        :param e_layers: Number of TFS encoder layers (default: 3).
        :param heads: Number of attention heads (default: 8).
        :param dropout:  Dropout rate (default: 0.1).
        :param expert_num: Number of experts in MOE, set to 0 to disable MOE (default: 4).
        :param kan_div: Division factor for KAN hidden dimension (default: 2).
        :param k: Top-k frequencies to keep in frequency weighting module (default: 5).
        :param aggregated_norm: Whether to use normalization, 1 for True, 0 for False (default: 1).
        :param use_instance_scale: Whether to use instance normalization (default: True).
    """

    def __init__(self,
                 input_window_size: int,
                 input_vars: int = 1,
                 output_window_size: int = 1,
                 d_model: int = 512,
                 patch_len: int = 16,
                 stride: int = 8,
                 e_layers: int = 3,
                 heads: int = 8,
                 dropout: float = 0.1,
                 expert_num: int = 4,
                 kan_div: int = 2,
                 k: int = 5,
                 aggregated_norm: int = 1,
                 use_instance_scale: bool = True):
        super(DTAF, self).__init__()

        # Store configuration
        self.input_window_size = input_window_size
        self.input_vars = input_vars
        self.output_window_size = output_window_size
        self.d_model = d_model
        self.patch_len = patch_len
        self.stride = stride
        self.e_layers = e_layers
        self.heads = heads
        self.dropout_rate = dropout
        self.expert_num = expert_num
        self.kan_div = kan_div
        self.k = k
        self.aggregated_norm = aggregated_norm
        self.use_instance_scale = use_instance_scale

        # Calculate patch number
        self.patch_num = int((self.input_window_size - self.patch_len) / self.stride + 2)

        # Patch embedding
        padding = self.stride
        self.patch_embedding = PatchEmbedding(
            d_model=self.d_model,
            patch_len=self.patch_len,
            stride=self.stride,
            padding=padding,
            dropout=self.dropout_rate
        )

        # TFS layers
        self.TFSs = nn.ModuleList([
            TFS(
                input_dim=self.d_model,
                patch_num=self.patch_num,
                dropout=self.dropout_rate,
                expert_num=self.expert_num,
                kan_div=self.kan_div,
                aggregated_norm=self.aggregated_norm
            ) for _ in range(self.e_layers)
        ])

        # Attention layers
        self.temporal_attention = Attention(self.d_model, self.heads, self.dropout_rate)
        self.frequency_attention = Attention(self.d_model, self.heads, self.dropout_rate)

        # Predictor
        self.predictor = Predict(
            nf=2 * self.d_model * self.patch_num,
            target_window=self.output_window_size,
            dropout=self.dropout_rate
        )

        # Normalization layers
        self.drop = nn.Dropout(self.dropout_rate)
        self.norm = nn.LayerNorm(self.d_model)

        # Instance normalization
        if self.use_instance_scale:
            self.inst_scaler = InstanceStandardScale(self.input_vars, 1e-5)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor = None) -> torch.Tensor:
        """
            Forward pass of DTAF model.

            :param x_enc: Input tensor of shape (batch_size, input_window_size, input_vars)
            :param x_mask: Optional mask tensor of shape (batch_size, input_window_size, input_vars)
            :return: Output tensor of shape (batch_size, output_window_size, input_vars)
        """
        device = x.device

        # Instance Normalization
        if self.use_instance_scale:
            x = self.inst_scaler.fit_transform(x, x_mask)

        # Handle mask
        if x_mask is not None:
            x = x * x_mask

        # Patch & Embedding:  (B, L, D) -> (B, D, num_patches, d_model)
        enc_out, _ = self.patch_embedding(x.transpose(1, 2))
        # enc_out shape: (B, D, P, d_model) where P is patch_num

        # TFS layers
        enc_out_TFS = enc_out
        for i in range(self.e_layers):
            agg, stables = self.TFSs[i](enc_out_TFS)
            # Reshape for layer norm:  (B, D, P, d_model) -> (B*D, P, d_model)
            B_cur, D_cur, P_cur, d_cur = agg.shape
            agg_flat = agg.reshape(B_cur * D_cur, P_cur, d_cur)
            enc_flat = enc_out_TFS.reshape(B_cur * D_cur, P_cur, d_cur)

            normed = self.norm(self.drop(agg_flat) + enc_flat)
            enc_out_TFS = normed.reshape(B_cur, D_cur, P_cur, d_cur)

        # Frequency Weighting Module (FWM)
        enc_out = enc_out_TFS
        H_t = enc_out

        # Reshape for FFT: (B, D, P, d_model) -> (B*D, P, d_model)
        B_cur, D_cur, P_cur, d_cur = enc_out.shape
        enc_flat = enc_out.reshape(B_cur * D_cur, P_cur, d_cur)

        # Compute frequency importance weights
        freq = torch.fft.rfft(enc_flat, dim=1)  # FFT along patch dimension
        freq_len = freq.shape[1]

        # Calculate frequency change magnitude
        wave = torch.zeros(B_cur * D_cur, freq_len, d_cur).to(device)
        if freq_len > 1:
            wave[:, 1:, :] = torch.exp(torch.abs(freq[:, 1:, :]) - torch.abs(freq[:, :-1, :]))

        # Select top-k frequencies
        k_actual = min(self.k, freq_len)
        topk_values, topk_indices = torch.topk(wave, k_actual, dim=1)
        mask = torch.zeros_like(freq, dtype=torch.bool)
        mask.scatter_(dim=1, index=topk_indices, value=True)

        # Filter and reconstruct
        filtered_freq = torch.where(mask, freq, torch.zeros_like(freq))
        H_f_flat = torch.fft.irfft(filtered_freq, n=P_cur, dim=1)
        H_f_flat[:, 0, :] = enc_flat[:, 0, :]

        # Reshape back
        H_f = H_f_flat.reshape(B_cur, D_cur, P_cur, d_cur)

        # Dual-attention
        H_f = self.frequency_attention(H_f)
        H_t = self.temporal_attention(H_t)
        enc_out = torch.cat([H_t, H_f], dim=2)  # Concatenate along patch dimension
        # enc_out shape: (B, D, 2*P, d_model)

        # Prediction:  reshape and project
        enc_out = enc_out.permute(0, 1, 3, 2)  # (B, D, d_model, 2*P)
        out = self.predictor(enc_out)  # (B, D, output_window_size)
        out = out.permute(0, 2, 1)  # (B, output_window_size, D)

        # Inverse normalization
        if self.use_instance_scale:
            out = self.inst_scaler.inverse_transform(out)

        return out