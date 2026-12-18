#!/usr/bin/env python
# coding=utf-8

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from fast.data import InstanceStandardScale

class LinearEncoderLayer(nn.Module):
    """
        Linear encoder layer with learnable weights.
    """

    def __init__(self, d_model: int, d_ff: int, token_num: int, dropout: float = 0.1, activation: str = 'gelu'):
        super(LinearEncoderLayer, self).__init__()

        self.d_model = d_model
        self.d_ff = d_ff
        self.token_num = token_num

        self.norm1 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Linear attention components
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        init_weight_mat = torch.eye(self.token_num) * 1.0 + torch.randn(self.token_num, self.token_num) * 1.0
        self.weight_mat = nn.Parameter(init_weight_mat[None, :, :])

        # FFN
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.activation = F.gelu if activation == 'gelu' else F.relu
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        """
            :param x: shape (batch_size, token_num, d_model)
        """
        values = self.v_proj(x)

        A = F.softplus(self.weight_mat)
        A = F.normalize(A, p=1, dim=-1)
        A = self.dropout(A)

        new_x = A @ values

        x = x + self.dropout(self.out_proj(new_x))
        x = self.norm1(x)

        y = self.dropout(self.activation(self.conv1(x.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        output = self.norm2(x + y)

        return output


class LinearEncoder(nn.Module):
    """
        Stack of LinearEncoderLayer modules.
    """

    def __init__(self, layers: list, norm_layer: nn.Module = None):
        super(LinearEncoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)

        if self.norm is not None:
            x = self.norm(x)

        return x


class OLinear(nn.Module):
    """
        OLinear: A Linear Model for Time Series Forecasting in Orthogonally Transformed Domain
        NeurIPS 2025 Wenzhen Yue, Yong Liu, Haoxuan Li, Hao Wang, Xianghua Ying, Ruohao Guo, Bowei Xing, Ji Shi

        url: https://arxiv.org/pdf/2505.08550

        Author provided code: https://github.com/jackyue1994/OLinear

        :param input_window_size: input sequence length.
        :param input_vars:  number of input variables (channels).
        :param output_window_size: output prediction length.
        :param d_model: dimension of the model (hidden size).
        :param d_ff: dimension of feedforward network.
        :param num_layers: number of encoder layers.
        :param embed_size: embedding dimension for tokens.
        :param dropout: dropout rate.
        :param activation: activation function ('gelu' or 'relu').
        :param q_mat_file: path to Q matrix file (. npy) for orthogonal transformation.
        :param q_out_mat_file: path to output Q matrix file (.npy).
        :param q_chan_indep: whether to use channel-independent Q matrices.
        :param data_root: root directory for data files (optional).
        :param use_instance_scale: whether to use instance standard scaling (RevIN).
    """

    def __init__(self,
                 input_window_size: int,
                 input_vars: int,
                 output_window_size: int = 1,
                 d_model: int = 64,
                 d_ff: int = 256,
                 num_layers: int = 2,
                 embed_size: int = 32,
                 dropout: float = 0.1,
                 activation: str = 'gelu',
                 q_mat_file: str = None,
                 q_out_mat_file: str = None,
                 q_chan_indep: bool = False,
                 data_root: str = None,
                 use_instance_scale: bool = True):
        super(OLinear, self).__init__()

        self.input_window_size = input_window_size
        self.input_vars = input_vars
        self.output_window_size = output_window_size
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.embed_size = embed_size
        self.dropout_rate = dropout
        self.q_chan_indep = q_chan_indep

        # Load Q matrices
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Handle Q matrix loading
        if q_mat_file is None:
            # Generate identity matrix if not provided
            if q_chan_indep:
                self.Q_mat = torch.eye(input_window_size).unsqueeze(0).repeat(input_vars, 1, 1)
            else:
                self.Q_mat = torch.eye(input_window_size)
        else:
            q_mat_path = self._resolve_path(q_mat_file, data_root)
            self.Q_mat = torch.from_numpy(np.load(q_mat_path)).to(torch.float32)

        if q_out_mat_file is None:
            # Generate identity matrix if not provided
            if q_chan_indep:
                self.Q_out_mat = torch.eye(output_window_size).unsqueeze(0).repeat(input_vars, 1, 1)
            else:
                self.Q_out_mat = torch.eye(output_window_size)
        else:
            q_out_mat_path = self._resolve_path(q_out_mat_file, data_root)
            self.Q_out_mat = torch.from_numpy(np.load(q_out_mat_path)).to(torch.float32)

        self.Q_mat = self.Q_mat.to(device)
        self.Q_out_mat = self.Q_out_mat.to(device)

        # Validate Q matrix dimensions
        if q_chan_indep:
            assert self.Q_mat.ndim == 3 and self.Q_mat.shape[0] == input_vars
            assert self.Q_out_mat.ndim == 3 and self.Q_out_mat.shape[0] == input_vars
        else:
            assert self.Q_mat.ndim == 2 and self.Q_mat.shape[0] == input_window_size
            assert self.Q_out_mat.ndim == 2 and self.Q_out_mat.shape[0] == output_window_size

        # Embeddings
        self.embeddings = nn.Parameter(torch.randn(1, embed_size))

        # Projection layers
        self.fc = nn.Sequential(
            nn.Linear(output_window_size * embed_size, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, output_window_size)
        )

        self.use_instance_scale = use_instance_scale

        # RevIN layer
        if self.use_instance_scale:
            self.inst_scaler = InstanceStandardScale(self.input_vars, 1e-5)

        self.dropout = nn.Dropout(dropout)

        # Encoder layers
        encoder_layers = [
            LinearEncoderLayer(
                d_model=d_model,
                d_ff=d_ff,
                token_num=input_vars,
                dropout=dropout,
                activation=activation
            ) for _ in range(num_layers)
        ]

        self.encoder = LinearEncoder(
            encoder_layers,
            norm_layer=nn.LayerNorm(d_model)
        )

        # Orthogonal transformation projector
        self.ortho_trans = nn.Sequential(
            nn.Linear(input_window_size * embed_size, d_model),
            self.encoder,
            nn.Linear(d_model, output_window_size * embed_size)
        )

        # Learnable delta parameters
        self.delta1 = nn.Parameter(torch.zeros(1, input_vars, 1, input_window_size))
        self.delta2 = nn.Parameter(torch.zeros(1, input_vars, 1, output_window_size))

    def _resolve_path(self, file_path: str, root_path: str = None):
        """Resolve file path, checking root directory if needed."""
        if os.path.isfile(file_path):
            return file_path
        if root_path is not None:
            full_path = os.path.join(root_path, file_path)
            if os.path.isfile(full_path):
                return full_path
        raise FileNotFoundError(f"Cannot find file: {file_path}")

    def tokenEmb(self, x: torch.Tensor, embeddings: torch.Tensor):
        """
            Token embedding with dimension extension.
            :param x: (B, T, N) -> (B, N, T)
            :return: (B, N, T, D)
        """
        if self.embed_size <= 1:
            return x.transpose(-1, -2).unsqueeze(-1)

        x = x.transpose(-1, -2).unsqueeze(-1)  # (B, N, T, 1)
        return x * embeddings  # (B, N, T, D)

    def Fre_Trans(self, x: torch.Tensor):
        """
            Frequency domain transformation.
            :param x: (B, N, T, D)
            :return: (B, N, tau, D)
        """
        B, N, T, D = x.shape
        assert T == self.input_window_size

        x = x.transpose(-1, -2)  # (B, N, D, T)

        # Orthogonal transformation
        if self.q_chan_indep:
            x_trans = torch.einsum('bndt,ntv->bndv', x, self.Q_mat.transpose(-1, -2))
        else:
            x_trans = torch.einsum('bndt,tv->bndv', x, self.Q_mat.transpose(-1, -2)) + self.delta1

        assert x_trans.shape[-1] == self.input_window_size

        # Transformer processing
        x_trans = self.ortho_trans(x_trans.flatten(-2)).reshape(B, N, D, self.output_window_size)

        # Inverse orthogonal transformation
        if self.q_chan_indep:
            x = torch.einsum('bndt,ntv->bndv', x_trans, self.Q_out_mat)
        else:
            x = torch.einsum('bndt,tv->bndv', x_trans, self.Q_out_mat) + self.delta2

        x = x.transpose(-1, -2)  # (B, N, tau, D)
        return x

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor = None) -> torch.Tensor:
        """
            Forward pass of OLinear model.

            :param x: input tensor of shape (batch_size, input_window_size, input_vars)
            :param x_mask: optional mask tensor (not used in basic version)
            :return: output tensor of shape (batch_size, output_window_size, input_vars)
        """

        # RevIN normalization
        if self.use_instance_scale:
            x = self.inst_scaler.fit_transform(x, x_mask)

        if x_mask is not None:
            x[~x_mask] = 0.

        x_ori = x

        # Embedding:  (B, T, N) -> (B, N, T, D)
        x = self.tokenEmb(x_ori, self.embeddings)

        # Frequency transformation:  (B, N, T, D) -> (B, N, tau, D)
        x = self.Fre_Trans(x)

        # Linear projection: (B, N, tau*D) -> (B, N, tau)
        out = self.fc(x.flatten(-2)).transpose(-1, -2)

        # Dropout
        out = self.dropout(out)

        # RevIN denormalization
        if self.use_instance_scale:
            out = self.inst_scaler.inverse_transform(out)

        return out