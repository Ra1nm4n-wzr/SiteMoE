#!/usr/bin/env python
# encoding: utf-8

"""
    Shapelet-based Anomaly Detector for Window-level Binary Classification

    改进：
    - 二分类输出（正常/异常）
    - 更深的分类头
    - 支持 mask 和缺失值
    - 添加注意力机制
    - 与 TSLDataset 完美兼容
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Literal, Dict, Tuple, List, Optional
from ...data import PatchMaker

DistanceType = Literal['min_euclidean', 'max_product', 'max_cosine', 'max_cross_correlation']


# ==================== 保持原有的 ShapeletBlock 和 ShapeletLayer ====================
class ShapeletBlock(nn.Module):
    """
        Shapelet block for time series.
    """

    def __init__(self,
                 n_vars: int,
                 shapelet_len: int,
                 shapelet_num: int = 3,
                 distance: DistanceType = 'min_euclidean'):
        super(ShapeletBlock, self).__init__()

        self.n_vars = n_vars
        self.shapelet_len = shapelet_len
        self.shapelet_num = shapelet_num
        self.distance = distance

        self.candidates = nn.Parameter(torch.rand(n_vars, shapelet_num, shapelet_len))

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        """
            :param x: [batch, window_size, n_vars]
            :param x_mask:  [batch, window_size, n_vars] (1=valid, 0=missing)
            :return: [batch, shapelet_num]
        """
        batch_size, window_size, n_vars = x.shape
        patch_maker = PatchMaker(seq_len=window_size, patch_len=self.shapelet_len)

        x_segments = patch_maker(x)  # -> [b, v, p, l]
        mask_segments = patch_maker(x_mask)

        if self.distance == 'min_euclidean':
            diff = (x_segments.unsqueeze(3) - self.candidates.unsqueeze(0).unsqueeze(2)) ** 2
            masked_diff = diff * mask_segments.unsqueeze(3)
            dist = masked_diff.sum(dim=(1, 4)) / (mask_segments.sum(dim=(1, -1)).unsqueeze(-1) + 1e-6)
            dist, _ = dist.min(dim=1)
            return dist

        elif self.distance == 'max_product':
            x_clean = torch.nan_to_num(x_segments, nan=0.0)
            x_masked = x_clean * mask_segments

            prod = torch.einsum('b v p l, v s l -> b p s', x_masked, self.candidates)
            valid_cnt = mask_segments.sum(dim=(1, 3))
            prod = prod / (valid_cnt.unsqueeze(-1) + 1e-6)
            prod, _ = prod.max(dim=1)

            return prod

        elif self.distance == 'max_cosine':
            x_masked = x_segments * mask_segments
            cand = self.candidates

            x_norm = F.normalize(x_masked, dim=-1)
            cand_norm = F.normalize(cand, dim=-1)

            cos = torch.einsum('b v p l, v s l -> b p s', x_norm, cand_norm)
            cos, _ = cos.max(dim=1)
            return cos

        elif self.distance == 'max_cross_correlation':
            valid_len = mask_segments.sum(dim=-1, keepdim=True) + 1e-6
            x_centered = (x_segments * mask_segments) - \
                         (x_segments * mask_segments).sum(dim=-1, keepdim=True) / valid_len
            cand_centered = self.candidates - self.candidates.mean(dim=-1, keepdim=True)

            x_norm = F.normalize(x_centered, dim=-1)
            cand_norm = F.normalize(cand_centered, dim=-1)

            corr = torch.einsum('b v p l, v s l -> b p s', x_norm, cand_norm)
            corr, _ = corr.max(dim=1)
            return corr

        else:
            raise ValueError(f"Unknown distance type: {self.distance}")


class ShapeletLayer(nn.Module):
    def __init__(self,
                 n_vars: int,
                 shapelets_len_and_num: List[Tuple[int, int]],
                 distance: DistanceType = 'min_euclidean'):
        super(ShapeletLayer, self).__init__()

        self.n_vars = n_vars
        self.shapelets_len_and_num = shapelets_len_and_num
        self.distance = distance

        self.blocks = nn.ModuleList([
            ShapeletBlock(n_vars=self.n_vars, shapelet_len=shapelet_len, shapelet_num=shapelet_num, distance=distance)
            for i, (shapelet_len, shapelet_num) in enumerate(shapelets_len_and_num)
        ])

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor):
        """
            :param x: [batch_size, window_size, n_vars]
            :param x_mask: [batch_size, window_size, n_vars]
            :return: [batch_size, total_shapelet_num]
        """
        blocks_out = []
        for block in self.blocks:
            blocks_out.append(block(x, x_mask))

        out = torch.cat(blocks_out, dim=1)
        return out


# ==================== 新增：注意力模块 ====================
class ShapeletAttention(nn.Module):
    """
        对 shapelet 特征进行注意力加权
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.Tanh(),
            nn.Linear(feature_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
            :param x: [batch, feature_dim]
            :return:  [batch, feature_dim] (加权后的特征)
        """
        # 计算注意力权重
        attention_weights = self.attention(x)  # [batch, 1]
        attention_weights = torch.sigmoid(attention_weights)

        # 加权特征
        weighted_features = x * attention_weights

        return weighted_features


# ==================== 改进版：异常检测分类器 ====================
class ShapeletAnomalyDetector(nn.Module):
    """
        基于 Shapelet 的窗口级异常检测器

        改进：
        - 输出单个 logit（二分类）
        - 更深的分类头
        - 支持 attention
        - 支持 dropout 和 batch norm
        - 兼容 TSLDataset 的输入格式
    """

    def __init__(self,
                 n_vars: int,
                 shapelets_len_and_num: List[Tuple[int, int]],
                 distance: DistanceType = 'min_euclidean',
                 hidden_dims: List[int] = [128, 64],
                 dropout: float = 0.3,
                 use_attention: bool = True,
                 use_batch_norm: bool = True):
        """
            初始化异常检测器

            :param n_vars: 输入特征维度
            : param shapelets_len_and_num: [(shapelet_len, shapelet_num), ...]
            :param distance: 距离度量方式
            :param hidden_dims: 分类头的隐藏层维度列表
            :param dropout:  Dropout 比例
            :param use_attention: 是否使用注意力机制
            :param use_batch_norm: 是否使用 Batch Normalization
        """
        super().__init__()

        # Shapelet 特征提取层
        self.shapelet_layer = ShapeletLayer(
            n_vars=n_vars,
            shapelets_len_and_num=shapelets_len_and_num,
            distance=distance
        )

        # 计算 shapelet 特征总数
        self.total_shapelet_num = sum([num for length, num in shapelets_len_and_num])

        # 可选：注意力机制
        self.use_attention = use_attention
        if use_attention:
            self.attention = ShapeletAttention(self.total_shapelet_num)

        # 构建分类头
        layers = []
        input_dim = self.total_shapelet_num

        for hidden_dim in hidden_dims:
            # 线性层
            layers.append(nn.Linear(input_dim, hidden_dim))

            # Batch Normalization（可选）
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            # 激活函数
            layers.append(nn.ReLU())

            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            input_dim = hidden_dim

        # 最终输出层（单个 logit）
        layers.append(nn.Linear(input_dim, 1))

        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, x_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            前向传播

            :param x:  [batch, window_size, n_vars]
            :param x_mask:  [batch, window_size, n_vars] (可选)
            :return: [batch, 1] -> logits
        """
        # 如果没有提供 mask，创建全 1 mask
        if x_mask is None:
            x_mask = torch.ones_like(x)

        # 提取 shapelet 特征
        shapelet_features = self.shapelet_layer(x, x_mask)  # [batch, total_shapelet_num]

        # 可选：应用注意力
        if self.use_attention:
            shapelet_features = self.attention(shapelet_features)

        # 分类
        logits = self.classifier(shapelet_features)  # [batch, 1]

        return logits.squeeze(-1)  # [batch]


# ==================== 兼容 TSLDataset 的包装器 ====================
class ShapeletAnomalyDetectorWrapper(nn.Module):
    """
        包装器，使 ShapeletAnomalyDetector 兼容 TSLDataset 的输入格式

        TSLDataset 返回的是列表:  [x_seq, (x_mask), (ex_seq), ...]
    """

    def __init__(self,
                 n_vars: int,
                 shapelets_len_and_num: List[Tuple[int, int]],
                 distance: DistanceType = 'min_euclidean',
                 hidden_dims: List[int] = [128, 64],
                 dropout: float = 0.1,
                 use_attention: bool = True,
                 use_batch_norm: bool = True):
        super().__init__()

        self.detector = ShapeletAnomalyDetector(
            n_vars=n_vars,
            shapelets_len_and_num=shapelets_len_and_num,
            distance=distance,
            hidden_dims=hidden_dims,
            dropout=dropout,
            use_attention=use_attention,
            use_batch_norm=use_batch_norm
        )

    def forward(self, *inputs) -> torch.Tensor:
        """
            兼容 Trainer 的输入格式

            : param inputs: 可能是 (x,) 或 (x, x_mask) 或 (x, x_mask, ex, ...)
            :return: [batch] logits
        """
        # 解析输入
        x = inputs[0]  # [batch, window, n_vars]

        # 检查是否有 mask
        if len(inputs) > 1 and inputs[1] is not None:
            x_mask = inputs[1]  # [batch, window, n_vars]
        else:
            x_mask = None

        # 调用底层模型
        logits = self.detector(x, x_mask)

        return logits


