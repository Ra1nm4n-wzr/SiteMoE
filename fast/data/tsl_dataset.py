#!/usr/bin/env python
# encoding: utf-8

"""
    Time Series Label Dataset (TSL) with label aggregation strategies.
"""

import numpy as np
import torch
import torch.utils.data as data

from typing import Tuple, List, Union, Optional, Callable

from torch import Tensor


class TSLDataset(data.Dataset):
    """
        Time Series Label Dataset (TSL) with advanced label aggregation.

        **Label Aggregation Strategies:**
        - 'point': Use label at specific position (end/start/center/future)
        - 'any': Window label = 1 if ANY point in window has label 1 (OR logic)
        - 'all': Window label = 1 if ALL points in window have label 1 (AND logic)
        - 'majority': Window label = majority vote of labels in window
        - 'max': Window label = maximum label value in window
        - 'min': Window label = minimum label value in window
        - 'mean':  Window label = mean of labels in window (for regression)
        - 'last': Window label = label at last time step
        - 'first': Window label = label at first time step
        - 'custom': User-provided aggregation function

        : param ts:  Time series tensor, shape ``[ts_len, n_vars]``.
        :param labels: Label tensor, shape ``[ts_len]`` or ``[ts_len, label_dim]``.
        :param ts_mask: Mask tensor for time series.
        :param ex_ts: Exogenous time series.
        :param ex_ts_mask: Mask for exogenous variables.
        :param ex_ts2: Pre-known exogenous variables.
        : param label_classes: Class names for categorical labels.
        :param input_window_size: Input window size (lookback).
        :param label_aggregation:  Label aggregation strategy.
        : param label_position: Label position for 'point' strategy (deprecated if using aggregation).
        :param horizon: Time steps ahead for 'future' positioning.
        :param stride: Stride between consecutive windows.
        :param custom_aggregation_fn: Custom aggregation function.
        :param mark:  Dataset mark/name.
    """

    def __init__(self,
                 ts: torch.Tensor,
                 labels: torch.Tensor,
                 ts_mask: Optional[torch.Tensor] = None,
                 ex_ts: Optional[torch.Tensor] = None,
                 ex_ts_mask: Optional[torch.Tensor] = None,
                 ex_ts2: Optional[torch.Tensor] = None,
                 label_classes: Optional[np.ndarray] = None,
                 input_window_size: int = 10,
                 label_aggregation: str = 'point',
                 label_position: str = 'end',
                 horizon: int = 0,
                 stride: int = 1,
                 custom_aggregation_fn: Optional[Callable] = None,
                 mark: Optional[str] = None):

        # Validate time series
        assert ts.ndim == 2, "Time series must be a 2D tensor with shape [ts_len, n_vars]."
        assert labels is not None, "Labels are required for TSLDataset."

        # Validate labels
        if labels.ndim == 1:
            labels = labels.unsqueeze(1)  # Convert to [ts_len, 1]
        assert labels.shape[0] == ts.shape[0], \
            f"Labels length ({labels.shape[0]}) must match time series length ({ts.shape[0]})."

        # Validate masks
        if ts_mask is not None:
            assert ts.shape == ts_mask.shape, "ts_mask shape must match ts shape."

        if ex_ts is not None:
            assert ts.shape[0] == ex_ts.shape[0], "ex_ts length must match ts length."
            if ex_ts_mask is not None:
                assert ex_ts.shape == ex_ts_mask.shape, "ex_ts_mask shape must match ex_ts shape."

        if ex_ts2 is not None:
            assert ts.shape[0] == ex_ts2.shape[0], "ex_ts2 length must match ts length."

        # Validate label aggregation
        valid_aggregations = ['point', 'any', 'all', 'majority', 'max', 'min', 'mean', 'last', 'first', 'custom']
        assert label_aggregation in valid_aggregations, \
            f"label_aggregation must be one of {valid_aggregations}, got '{label_aggregation}'."

        if label_aggregation == 'custom':
            assert custom_aggregation_fn is not None, \
                "custom_aggregation_fn must be provided when label_aggregation='custom'."

        # Validate label position
        assert label_position in ['end', 'start', 'center', 'future'], \
            f"label_position must be one of ['end', 'start', 'center', 'future'], got '{label_position}'."

        # Store parameters
        self.input_window_size = input_window_size
        self.label_aggregation = label_aggregation
        self.label_position = label_position
        self.horizon = horizon
        self.stride = stride
        self.custom_aggregation_fn = custom_aggregation_fn
        self.mark = mark

        # Store dimensions
        self.input_vars = ts.shape[1]
        self.label_dim = labels.shape[1]
        self.ex_vars = ex_ts.shape[1] if ex_ts is not None else None
        self.ex2_vars = ex_ts2.shape[1] if ex_ts2 is not None else None
        self.device = ts.device

        # Calculate sample number
        if label_aggregation in ['point'] and label_position == 'future':
            self.sample_num = (ts.shape[0] - input_window_size - horizon) // stride + 1
        else:
            self.sample_num = (ts.shape[0] - input_window_size + 1) // stride

        assert self.sample_num > 0, \
            f"No valid samples can be generated.  ts_len={ts.shape[0]}, window={input_window_size}, horizon={horizon}"

        # Store data
        self.ts = ts
        self.labels = labels
        self.ts_mask = ts_mask
        self.ex_ts = ex_ts
        self.ex_ts_mask = ex_ts_mask
        self.ex_ts2 = ex_ts2
        self.label_classes = label_classes

        # Split metadata
        self.ratio = 1.0

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return self.sample_num

    def _aggregate_labels(self, window_labels: torch.Tensor) -> torch.Tensor:
        """
            Aggregate labels within a window.

            : param window_labels: Labels in the window, shape [window_size] or [window_size, label_dim]
            :return:  Aggregated label
        """
        if self.label_aggregation == 'any':
            # Binary:  1 if ANY label in window is 1
            return (window_labels.sum() > 0).long()

        elif self.label_aggregation == 'all':
            # Binary: 1 if ALL labels in window are 1
            return (window_labels.sum() == window_labels.numel()).long()

        elif self.label_aggregation == 'majority':
            # Majority vote (for classification)
            if window_labels.dim() == 1:
                # Binary classification
                return (window_labels.float().mean() > 0.5).long()
            else:
                # Multi-class:  use mode
                return window_labels.mode(dim=0)[0]

        elif self.label_aggregation == 'max':
            return window_labels.max()

        elif self.label_aggregation == 'min':
            return window_labels.min()

        elif self.label_aggregation == 'mean':
            # For regression
            return window_labels.float().mean()

        elif self.label_aggregation == 'last':
            return window_labels[-1]

        elif self.label_aggregation == 'first':
            return window_labels[0]

        elif self.label_aggregation == 'custom':
            return self.custom_aggregation_fn(window_labels)

        else:
            raise ValueError(f"Unknown aggregation strategy: {self.label_aggregation}")

    def __getitem__(self, index: int) -> tuple[list[Tensor], list[Tensor]]:
        """
            Retrieve the sample at the specified index.

            :param index: Index of the sample.
            :return: Tuple of (input_list, label)
        """
        # Calculate window position
        start_x = self.stride * index
        end_x = start_x + self.input_window_size

        # Extract input window
        x_seq = self.ts[start_x:end_x]
        input_list = [x_seq]

        # Add time series mask
        if self.ts_mask is not None:
            x_seq_mask = self.ts_mask[start_x:end_x]
            input_list.append(x_seq_mask)

        # Add exogenous variables
        if self.ex_ts is not None:
            ex_seq = self.ex_ts[start_x:end_x]
            input_list.append(ex_seq)

            if self.ex_ts_mask is not None:
                ex_seq_mask = self.ex_ts_mask[start_x:end_x]
                input_list.append(ex_seq_mask)

        # Add pre-known exogenous variables
        if self.ex_ts2 is not None:
            ex2_seq = self.ex_ts2[start_x:end_x]
            input_list.append(ex2_seq)

        # Extract label based on strategy
        if self.label_aggregation == 'point':
            # Original point-based labeling
            if self.label_position == 'end':
                label_idx = end_x - 1
            elif self.label_position == 'start':
                label_idx = start_x
            elif self.label_position == 'center':
                label_idx = start_x + self.input_window_size // 2
            elif self.label_position == 'future':
                label_idx = end_x + self.horizon - 1
            else:
                label_idx = end_x - 1

            label = self.labels[label_idx]
        else:
            # Window-based aggregation
            window_labels = self.labels[start_x:end_x]
            label = self._aggregate_labels(window_labels)

        # Squeeze label if single-dimensional
        if self.label_dim == 1 and label.dim() > 0:
            label = label.squeeze()
        label_list = [label]

        return input_list, label_list

    def __str__(self) -> str:
        """String representation of the dataset."""
        params = {
            'device': self.device,
            'ratio': self.ratio,
            'sample_num': self.sample_num,
            'input_window_size': self.input_window_size,
            'label_aggregation': self.label_aggregation,
            'stride': self.stride,
            'input_vars': self.input_vars,
            'label_dim': self.label_dim
        }

        if self.mark is not None:
            params['mark'] = self.mark

        if self.label_aggregation == 'point':
            params['label_position'] = self.label_position
            if self.horizon > 0:
                params['horizon'] = self.horizon

        if self.ts_mask is not None:
            density = self.ts_mask.sum() / (self.ts_mask.shape[0] * self.ts_mask.shape[1])
            params['ts_mask_density'] = round(float(density), 4)

        if self.ex_ts is not None:
            params['ex_vars'] = self.ex_vars

        if self.ex_ts2 is not None:
            params['ex2_vars'] = self.ex2_vars

        if self.label_classes is not None:
            params['num_classes'] = len(self.label_classes)

        params_str = ', '.join([f'{key}={value}' for key, value in params.items()])
        return f'TSLDataset({params_str})'

    def split(self,
              start_ratio: float,
              end_ratio: float,
              is_strict: bool = False,
              mark: Optional[str] = None) -> 'TSLDataset':
        """Split the dataset by ratio."""
        assert 0 <= start_ratio < end_ratio <= 1, "Invalid split ratios."

        ts_len = self.ts.shape[0]
        start_idx = int(ts_len * start_ratio)
        end_idx = int(ts_len * end_ratio)

        # Split tensors
        split_ts = self.ts[start_idx:end_idx]
        split_labels = self.labels[start_idx:end_idx]
        split_ts_mask = self.ts_mask[start_idx:end_idx] if self.ts_mask is not None else None
        split_ex_ts = self.ex_ts[start_idx:end_idx] if self.ex_ts is not None else None
        split_ex_ts_mask = self.ex_ts_mask[start_idx:end_idx] if self.ex_ts_mask is not None else None
        split_ex_ts2 = self.ex_ts2[start_idx:end_idx] if self.ex_ts2 is not None else None

        # Create new dataset
        split_dataset = TSLDataset(
            ts=split_ts,
            labels=split_labels,
            ts_mask=split_ts_mask,
            ex_ts=split_ex_ts,
            ex_ts_mask=split_ex_ts_mask,
            ex_ts2=split_ex_ts2,
            label_classes=self.label_classes,
            input_window_size=self.input_window_size,
            label_aggregation=self.label_aggregation,
            label_position=self.label_position,
            horizon=self.horizon,
            stride=self.stride,
            custom_aggregation_fn=self.custom_aggregation_fn,
            mark=mark
        )

        split_dataset.ratio = end_ratio - start_ratio
        return split_dataset

    def get_label_distribution(self) -> dict:
        """Get label distribution."""
        if self.labels.dtype == torch.long:
            unique, counts = torch.unique(self.labels, return_counts=True)
            distribution = {int(u): int(c) for u, c in zip(unique, counts)}

            if self.label_classes is not None:
                distribution = {self.label_classes[k]: v for k, v in distribution.items()}

            return distribution
        else:
            return {
                'min': float(self.labels.min()),
                'max': float(self.labels.max()),
                'mean': float(self.labels.mean()),
                'std': float(self.labels.std())
            }

    def to(self, device: Union[str, torch.device]) -> 'TSLDataset':
        """Move dataset to a different device."""
        self.ts = self.ts.to(device)
        self.labels = self.labels.to(device)

        if self.ts_mask is not None:
            self.ts_mask = self.ts_mask.to(device)
        if self.ex_ts is not None:
            self.ex_ts = self.ex_ts.to(device)
        if self.ex_ts_mask is not None:
            self.ex_ts_mask = self.ex_ts_mask.to(device)
        if self.ex_ts2 is not None:
            self.ex_ts2 = self.ex_ts2.to(device)

        self.device = torch.device(device)
        return self