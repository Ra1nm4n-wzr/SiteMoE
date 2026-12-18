#!/usr/bin/env python
# encoding: utf-8

"""
    Time Series Label (TSL) dataset loading module for classification and regression tasks.

    This module manages metadata and loading functions for time series datasets with labels.
    Each dataset can be loaded from single or multiple CSV files.

    Supports:
    - Classification tasks (categorical labels)
    - Regression tasks (numerical labels)
    - Single-source and multi-source datasets
    - Sparse/masked time series data
    - Exogenous variables
"""

import os
import random
import logging
import zipfile

from typing import Literal, Tuple, List, Union, Dict, Any, Optional
from pathlib import Path

from fast.data import TSLDataset
from fast.data.processing import load_tsl_datasets

TSLDatasetSequence = Union[TSLDataset, Tuple[TSLDataset, ...], List[TSLDataset]]

# ==================== Single Source Classification Datasets ====================
classification_metadata = {
    "CIC_IDS2017": {
        "path": "{root}/network/TrafficLabelling/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "columns": {
            "features": [
                'Flow Duration',
                'Total Fwd Packets',
                'Total Backward Packets',
                'Total Length of Fwd Packets',
                'Total Length of Bwd Packets',
                'Flow Bytes/s',
                'Flow Packets/s',
                'Flow IAT Mean',
                'Flow IAT Std',
                'Flow IAT Max',
                'Flow IAT Min',
                'Packet Length Mean',
                'Packet Length Std',
                'Packet Length Variance',
                'Max Packet Length',
                'Min Packet Length',
                'Average Packet Size',
                'SYN Flag Count',
                'ACK Flag Count',
                'RST Flag Count',
                'FIN Flag Count',
                'PSH Flag Count',
                'Down/Up Ratio',
                'Fwd Packets/s',
            ],
            "label": ['Label'],
            "label_aggregation": "any",
        }
    }
}

# ==================== Combine All Metadata ====================
tsl_metadata = dict()
tsl_metadata.update(classification_metadata)


# ==================== Dataset Preparation Function ====================
def prepare_tsl_datasets(data_root: str,
                         dataset_name: str,
                         input_window_size: Optional[int] = None,
                         label_position: Optional[str] = None,
                         label_aggregation: Optional[str] = None,
                         horizon: Optional[int] = None,
                         stride: int = 1,
                         split_ratios: Optional[Union[int, float, Tuple[float, ...], List[float]]] = None,
                         device: Union[Literal['cpu', 'mps', 'cuda'], str] = 'cpu',
                         **task_kwargs: Dict[str, Any]) -> TSLDatasetSequence:
    """
        Prepare TSLDataset(s) for classification/regression tasks.

        :param data_root: Root directory containing the time series data.
        :param dataset_name: Name of the dataset (must be in tsl_metadata).
        :param input_window_size: Input window size (lookback). If None, uses metadata default.
        :param label_aggregation: Label aggregation method ('point', 'mean', 'sum', etc.). If None, uses metadata default.
        :param label_position: Label positioning ('end', 'start', 'center', 'future'). If None, uses metadata default.
        :param horizon: Time steps ahead for 'future' positioning. If None, uses metadata default.
        :param stride: Stride between consecutive windows.
        :param split_ratios: Split ratios for train/val/test (e.g., (0.7, 0.1, 0.2)).
        :param device: Target device ('cpu', 'cuda', 'mps').
        :param task_kwargs:  Additional task settings:
                          - mask_variables: bool, whether to mask time series
                          - use_ex: bool, whether to use exogenous variables
                          - mask_ex_variables: bool, whether to mask exogenous variables
                          - use_ex2: bool, whether to use pre-known exogenous variables
                          - label_type: str, override metadata label type ('auto', 'categorical', 'numerical')
        :return: TSLDataset or list of TSLDataset objects.
    """
    # Validate dataset name
    assert dataset_name in tsl_metadata, \
        f"Dataset '{dataset_name}' not found in metadata. The dataset name should be one of {list(tsl_metadata.keys())}."

    given_metadata = tsl_metadata[dataset_name]

    # Get and format path
    path = given_metadata['path']
    if isinstance(path, str):
        path = os.path.normpath(path.format(root=data_root))
        if not os.path.exists(path):
            raise FileNotFoundError(f'File not found: {path}')
    elif isinstance(path, (tuple, list)) and len(path) == 2:
        # Support ZIP files like SSTDataset
        path = (os.path.normpath(path[0].format(root=data_root)), path[1])
    else:
        raise ValueError(f'Invalid path:  {path}.  It should be a string or a tuple/list of two strings.')

    # Extract task parameters
    task_mask = task_kwargs.get('mask_variables', False)
    task_use_ex = task_kwargs.get('use_ex', False)
    task_ex_mask = task_kwargs.get('mask_ex_variables', False)
    task_use_ex2 = task_kwargs.get('use_ex2', False)
    task_label_type = task_kwargs.get('label_type', given_metadata.get('label_type', 'auto'))

    # Extract column metadata
    columns = given_metadata['columns']
    features = columns.get('features', None)
    label_column = columns.get('label', None)

    if features is None or label_column is None:
        raise ValueError(f"Dataset '{dataset_name}' metadata must contain 'features' and 'label' columns.")

    ex_variables = columns.get('exogenous', None) if task_use_ex else None
    ex2_variables = columns.get('exogenous2', None) if task_use_ex2 else None

    # Use metadata defaults if not specified
    if input_window_size is None:
        input_window_size = given_metadata.get('window_size', 96)
    if label_aggregation is None:
        label_aggregation = given_metadata.get('label_aggregation', 'point')
    if label_position is None:
        label_position = given_metadata.get('label_position', 'end')
    if horizon is None:
        horizon = given_metadata.get('horizon', 0)

    # Prepare loading arguments
    load_tsl_args = {
        'filename': path,
        'variables': features,
        'label_column': label_column,
        'mask_variables': task_mask,
        'ex_variables': ex_variables,
        'mask_ex_variables': task_ex_mask,
        'ex2_variables': ex2_variables,
        'input_window_size': input_window_size,
        'label_aggregation': label_aggregation,  # 新增
        'label_position': label_position,
        'horizon': horizon,
        'stride': stride,
        'split_ratios': split_ratios,
        'device': device,
        'label_type': task_label_type
    }

    tsl_datasets = load_tsl_datasets(**load_tsl_args)
    return tsl_datasets

