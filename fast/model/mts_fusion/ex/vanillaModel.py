# =========================================================
# Vanilla Baselines for Backbone Compatibility Experiment
#
# Baselines:
#   1. VanillaGRU
#   2. VanillaLinear
#   3. VanillaTransformer
#
# Purpose:
#   Compare:
#       Vanilla Backbone
#       vs
#       Backbone + SiteMoE
#
# Reviewer-facing objective:
#   Verify framework-level compatibility
# =========================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. Vanilla GRU
# =========================================================

class VanillaGRU(nn.Module):

    def __init__(
        self,
        input_vars=1,
        hidden_dim=64,
        num_layers=2,
        output_vars=1,
        output_window_size=1,
    ):
        super().__init__()

        self.output_window_size = output_window_size
        self.output_vars = output_vars

        self.gru = nn.GRU(
            input_size=input_vars,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(
                hidden_dim,
                output_window_size * output_vars
            )
        )

    def forward(self, x, ex=None):

        # x:
        # [B, T, input_vars]

        out, h = self.gru(x)

        feat = h[-1]

        pred = self.head(feat)

        pred = pred.view(
            x.shape[0],
            self.output_window_size,
            self.output_vars
        )

        return pred


# =========================================================
# 2. Vanilla Linear
# =========================================================

class VanillaLinear(nn.Module):

    def __init__(
        self,
        input_window_size=10,
        input_vars=1,
        hidden_dim=64,
        output_window_size=1,
        output_vars=1,
    ):
        super().__init__()

        self.output_window_size = output_window_size
        self.output_vars = output_vars

        self.flatten = nn.Flatten()

        self.net = nn.Sequential(

            nn.Linear(
                input_window_size * input_vars,
                hidden_dim
            ),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                output_window_size * output_vars
            )
        )

    def forward(self, x, ex=None):

        # x:
        # [B, T, input_vars]

        x = self.flatten(x)

        pred = self.net(x)

        pred = pred.view(
            x.shape[0],
            self.output_window_size,
            self.output_vars
        )

        return pred


# =========================================================
# 3. Vanilla Transformer
# =========================================================

class VanillaTransformer(nn.Module):

    def __init__(
        self,
        input_vars=1,
        hidden_dim=64,
        num_layers=2,
        nhead=4,
        dropout=0.1,
        output_window_size=1,
        output_vars=1,
    ):
        super().__init__()

        self.output_window_size = output_window_size
        self.output_vars = output_vars

        self.input_proj = nn.Linear(
            input_vars,
            hidden_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.head = nn.Sequential(

            nn.Linear(hidden_dim, hidden_dim),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                output_window_size * output_vars
            )
        )

    def forward(self, x, ex=None):

        # x:
        # [B, T, input_vars]

        x = self.input_proj(x)

        x = self.encoder(x)

        # global temporal pooling

        feat = x.mean(dim=1)

        pred = self.head(feat)

        pred = pred.view(
            x.shape[0],
            self.output_window_size,
            self.output_vars
        )

        return pred