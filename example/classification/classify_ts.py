#!/usr/bin/env python
# encoding: utf-8

import os

import torch
import torch.optim as optim
from torch import nn

from dataset.manage_tsl_datasets import prepare_tsl_datasets
from fast import initial_seed, initial_logger, get_device, get_common_kwargs
from fast.data import StandardScale, MinMaxScale, scaler_fit, scaler_transform
from fast.metric import Evaluator, MSE
from fast.metric.metric import FocalLoss
from fast.model.base.shapelet_classify import ShapeletAnomalyDetectorWrapper
from fast.model.mts.dtaf import DTAF
from fast.model.mts.olinear import OLinear
from fast.stop import EarlyStop
from fast.train import Trainer

from fast.model.base import get_model_info, covert_weight_types
from fast.model.mts import COAT, GAIN
from fast.model.mts import DeepResidualNetwork
from fast.model.mts import GAR, AR, VAR, ANN, TimeSeriesRNN, EncoderDecoder
from fast.model.mts import NHiTS, DLinear, NLinear, RLinear, STD, Amplifier, PatchMLP
from fast.model.mts import STID, STNorm, MAGNet, GraphWaveNet, FourierGNN
from fast.model.mts import TemporalConvNet, CNNRNN, CNNRNNRes, LSTNet
from fast.model.mts import TimesFM, Timer, TSLANet
from fast.model.mts import TimesNet, PatchTST, STAEformer, iTransformer, TSMixer, TimeXer, TimeMixer
from fast.model.mts import Transformer, Informer, Autoformer, FiLM, Triformer, FEDformer, Crossformer, Pathformer

from dataset.prepare_xmcdc import load_xmcdc_as_sst, load_xmcdc_as_smt
from dataset.manage_sst_datasets import prepare_sst_datasets, verify_sst_datasets
from dataset.manage_smt_datasets import prepare_smt_datasets, verify_smt_datasets


def main():
    data_root = os.path.expanduser('~/data/time_series') if os.name == 'posix' else 'D:/data/time_series'
    torch_float_type = torch.float32
    ds_device, model_device = 'cpu', 'cuda:0'

    task_config = {}

    train_ds, val_ds, test_ds = prepare_tsl_datasets(
        data_root=data_root,
        dataset_name='CIC_IDS2017',
        input_window_size=8192,  # Or use None to use metadata default
        label_aggregation='any',
        stride=32,
        split_ratios=[0.7, 0.1, 0.2],
        device='cuda:0',
        **task_config
    )

    scaler = None #  scaler_fit(StandardScale(), train_ds.ts)

    print('\n'.join([str(ds) for ds in [train_ds, test_ds]]))

    ts_modeler = {
        'baseline': [ShapeletAnomalyDetectorWrapper, {'n_vars': 24, 'shapelets_len_and_num': [(2, 1), (4, 3), (6, 5)]}],
    }

    model_cls, user_args = ts_modeler['baseline']

    common_ds_args = get_common_kwargs(model_cls.__init__, train_ds.__dict__)
    combined_args = {**common_ds_args, **user_args}
    model = model_cls(**combined_args)

    model = covert_weight_types(model, torch_float_type)
    print(get_model_info(model))

    model_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(model_params, lr=0.0001, weight_decay=0.)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.996)
    stopper = EarlyStop(patience=5, delta=0.01, mode='rel')


    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    evaluator = Evaluator(['Accuracy', 'Precision', 'Recall', 'F1Score'])

    trainer = Trainer(get_device(model_device), model, is_initial_weights=True,
                      optimizer=optimizer, lr_scheduler=lr_scheduler, stopper=None,
                      criterion=criterion, evaluator=evaluator,
                      scaler=scaler)
    print(trainer)

    batch_size = 32
    trainer.fit(train_ds, val_ds,
                epoch_range=(1, 100), batch_size=batch_size, shuffle=True,
                verbose=2)

    if test_ds is not None:
        results = trainer.evaluate(test_ds, batch_size, None, False, is_online=False)
        print('test {}'.format(results))
    elif val_ds is not None:
        results = trainer.evaluate(val_ds, batch_size, None, False, is_online=False)
        print('val {}'.format(results))

    print('Good luck!')


if __name__ == '__main__':
    initial_seed(2025)
    initial_logger()
    main()

    # verify_sst_datasets()
    # verify_smt_datasets()
    # verify_smd_datasets()
