#!/usr/bin/env python
# encoding: utf-8
import json
import os
import sys

import numpy as np
import torch
import torch.optim as optim

from fast import initial_seed, initial_logger, get_device, get_common_kwargs
from fast.data import StandardScale, MinMaxScale, scaler_fit, scaler_transform
from fast.metric import Evaluator, MSE
from fast.stop import EarlyStop
from fast.train import Trainer

from fast.model.base import get_model_info, covert_weight_types
from fast.model.mts import DeepResidualNetwork
from fast.model.mts import GAR, AR, VAR, ANN, TimeSeriesRNN, EncoderDecoder
from fast.model.mts import NHiTS, DLinear, NLinear, RLinear, STD, Amplifier, PatchMLP
from fast.model.mts import STID, STNorm, MAGNet, GraphWaveNet, FourierGNN
from fast.model.mts import TemporalConvNet, CNNRNN, CNNRNNRes, LSTNet
from fast.model.mts import TimesFM, Timer, TSLANet
from fast.model.mts import TimesNet, PatchTST, STAEformer, iTransformer, TSMixer, TimeXer, TimeMixer
from fast.model.mts import Transformer, Informer, Autoformer, FiLM, Triformer, FEDformer, Crossformer, Pathformer
from fast.model.mts import COAT, GAIN, CTRL, CoDR

from fast.model.mts_fusion import ARX, NARXMLP, NARXRNN, SiteMoE
from fast.model.mts_fusion import DSAR, DGR, DGDR, MvT, GAINGE, TSPT, Cabin

from dataset.manage_sst_datasets import prepare_sst_datasets
from dataset.manage_smt_datasets import prepare_smt_datasets


def ts():
    data_root = os.path.expanduser('~/data/time_series') if os.name == 'posix' else 'D:/data/time_series'
    torch_float_type = torch.float32
    ds_device, model_device = 'cpu', 'cuda:0'

    task_config = {'ts': 'univariate'}
    train_ds, val_ds, test_ds = prepare_smt_datasets(data_root, 'ods-sparse-1day', 10, 1, 1, 1, (0.7, 0.1, 0.2),
                                                     'intra', ds_device, **task_config)
    # train_ds, val_ds, test_ds = prepare_smt_datasets(data_root, 'pvod-1day', 10, 1, 1, 1, (0.7, 0.1, 0.2), 'intra',
    #                                                  ds_device, **task_config)

    """
        Dynamic scalers.
    """
    scaler = scaler_fit(StandardScale(), train_ds.ts)  # scaler_fit(StandardScale(), train_ds.ts)

    print('\n'.join([str(ds) for ds in [train_ds, val_ds, test_ds]]))

    ts_modeler = {
        'gar': [GAR, {'activation': 'linear'}],
        'ar': [AR, {'activation': 'linear'}],
        'var': [VAR, {'activation': 'linear'}],
        'ann': [ANN, {'hidden_sizes': [32], 'activation': 'linear'}],
        'drn': [DeepResidualNetwork, {'hidden_size': 64, 'number_stacks': 7, 'number_blocks_per_stack': 1,
                                      'use_rnn': False}],
        'rnn': [TimeSeriesRNN, {'rnn_cls': 'gru', 'hidden_size': 32, 'num_layers': 1,
                                'bidirectional': False, 'dropout_rate': 0., 'decoder_way': 'mapping'}],
        'ed': [EncoderDecoder, {'rnn_cls': 'gru', 'hidden_size': 32, 'num_layers': 1,
                                'bidirectional': False, 'dropout_rate': 0., 'decoder_way': 'mapping'}],
        'tcn': [TemporalConvNet, {'num_channels': [32], 'kernel_size': 2, 'dropout_rate': 0.2}],
        'cnnrnn': [CNNRNN, {'cnn_out_channels': 50, 'cnn_kernel_size': 9,
                            'rnn_cls': 'gru', 'rnn_hidden_size': 32, 'rnn_num_layers': 1,
                            'rnn_bidirectional': False, 'dropout_rate': 0., 'decoder_way': 'mapping'}],
        'cnnrnnres': [CNNRNNRes, {'cnn_out_channels': 50, 'cnn_kernel_size': 9,
                                  'rnn_cls': 'gru', 'rnn_hidden_size': 32, 'rnn_num_layers': 1,
                                  'rnn_bidirectional': False, 'dropout_rate': 0., 'decoder_way': 'mapping',
                                  'residual_window_size': 5, 'residual_ratio': 0.1}],
        'lstnet': [LSTNet, {'cnn_out_channels': 50, 'cnn_kernel_size': 9,
                            'rnn_hidden_size': 50, 'rnn_num_layers': 1,
                            'skip_window_size': 24, 'skip_gru_hidden_size': 20,
                            'highway_window_size': 24, 'dropout_rate': 0.}],
        'nhits': [NHiTS, {'n_blocks': [1, 1, 1], 'n_layers': [2] * 8,
                          'hidden_size': [[512, 512], [512, 512], [512, 512]],
                          'pooling_sizes': [8, 8, 8], 'downsample_frequencies': [24, 12, 1],
                          'pooling_mode': 'max', 'interpolation_mode': 'linear',
                          'dropout': 0.0, 'activation': 'ReLU', 'initialization': 'lecun_normal',
                          'batch_normalization': False, 'shared_weights': False, 'naive_level': True}],
        'nlinear': [NLinear, {'mapping': 'gar'}],
        'dlinear': [DLinear, {'kernel_size': 25, 'mapping': 'gar', 'enable_ps_loss': False}],
        'rlinear': [RLinear, {'dropout_rate': 0., 'use_instance_scale': True, 'mapping': 'gar',
                              'd_model': 128}],  # AAAI 2025
        'std': [STD, {'kernel_size': 7, 'd_model': 128, 'use_instance_scale': True}],
        'amplifier': [Amplifier, {'kernel_size': 7, 'hidden_size': 128, 'use_sci_block': True,
                                  'use_instance_scale': True}],  # AAAI 2025
        'patchmlp': [PatchMLP, {'kernel_size': 13, 'd_model': 512, 'patch_lens': [48, 24, 12, 6],
                                'num_encoder_layers': 1, 'use_instance_scale': True}],  # AAAI 2025
        'transformer': [Transformer, {'label_window_size': 7, 'd_model': 128, 'num_heads': 8, 'num_encoder_layers': 1,
                                  'num_decoder_layers': 1, 'dim_ff': 512, 'dropout_rate': 0.}],
        'informer': [Informer, {'label_window_size': 1, 'd_model': 128, 'num_heads': 8, 'num_encoder_layers': 1,
                            'num_decoder_layers': 1, 'dim_ff': 1024, 'dropout_rate': 0.1}],
        'autoformer': [Autoformer, {'label_window_size': 0, 'd_model': 256, 'num_heads': 8,
                                    'num_encoder_layers': 1, 'num_decoder_layers': 1,
                                    'dim_ff': 1024, 'dropout_rate': 0., 'moving_avg': 7}],
        'fedformer': [FEDformer, {'label_window_size': 4, 'd_model': 256, 'num_heads': 8,
                                  'num_encoder_layers': 1, 'num_decoder_layers': 1,
                                  'dim_ff': 1024, 'activation': 'relu', 'moving_avg': 7, 'dropout_rate': 0.,
                                  'version': 'fourier', 'mode_select': 'random', 'modes': 32}],
        'film': [FiLM, {'d_model': 128, 'use_instance_scale': True}],
        'triformer': [Triformer, {'channels': 32, 'patch_sizes': [8, 3], 'mem_dim': 5}],
        'crossformer': [Crossformer, {'d_model': 128, 'num_heads': 8, 'num_encoder_layers': 1, 'num_decoder_layers': 1,
                                      'dim_ff': 512, 'dropout_rate': 0., 'factor': 5,
                                      'seg_len': 24, 'win_size': 2}],
        'timesnet': [TimesNet, {'d_model': 512, 'num_encoder_layers': 1, 'dim_ff': 2048, 'dropout_rate': 0.,
                                'num_kernels': 6, 'top_k': 5, 'use_instance_scale': False}],
        'patchtst': [PatchTST, {'d_model': 64, 'num_heads': 8, 'num_encoder_layers': 6, 'dim_ff': 256, 'patch_len': 5,
                            'patch_stride': 2, 'patch_padding': 2, 'use_instance_scale': True}],
        'staeformer': [STAEformer, {'input_dim': 1, 'output_dim': 1, 'input_embedding_dim': 24,
                                    'tod_steps_per_day': 24, 'tod_embedding_dim': 0, 'dow_embedding_dim': 0,
                                    'spatial_embedding_dim': 0, 'adaptive_embedding_dim': 80,
                                    'dim_ff': 256, 'num_heads': 4, 'num_layers': 3,
                                    'dropout_rate': 0.1, 'use_mixed_proj': True}],
        'itransformer': [iTransformer, {'d_model': 128, 'num_heads': 2, 'num_encoder_layers': 6, 'dim_ff': 512,
                                        'activation': 'relu', 'dropout_rate': 0., 'use_instance_scale': True}],
        'timesfm': [TimesFM, {'d_model': 64, 'num_heads': 2, 'num_layers': 2,
                              'dim_ff': 256, 'dropout_rate': 0.}],
        'timer': [Timer, {'patch_len': 4, 'd_model': 64, 'num_heads': 8, 'e_layers': 1, 'dim_ff': 512,
                          'activation': 'relu', 'dropout_rate': 0.}],
        'tsmixer': [TSMixer, {'num_blocks': 2, 'block_hidden_size': 2048, 'dropout_rate': 0.05,
                              'use_instance_scale': True}],  # TMLR 2023
        'timexer': [TimeXer, {'d_model': 512, 'num_heads': 8, 'num_encoder_layers': 2,
                              'dim_ff': 2048, 'dropout_rate': 0.05, 'activation': 'relu',
                              'patch_len': 16, 'use_instance_scale': True}],
        'timemixer': [TimeMixer, {'d_model': 16, 'num_heads': 8, 'num_encoder_layers': 1, 'dim_ff': 64,
                              'dropout_rate': 0.05, 'moving_avg': 25, 'top_k': 5, 'channel_independence': True,
                              'decomposition_method': 'moving_avg',
                              'down_sampling_method': 'avg', 'down_sampling_window': 1, 'down_sampling_layers': 1,
                              'use_instance_scale': True}],
        'tslanet': [TSLANet, {'patch_len': 2, 'patch_stride': None, 'embedding_dim': 64,
                          'mlp_hidden_size': None, 'num_blocks': 3, 'block_type': 'asb_icb', 'dropout_rate': 0.5,
                          'use_instance_scale': True}],  # ICML 2024
        'pathformer': [Pathformer, {'layer_nums': 3, 'k': 3, 'num_experts_list': None, 'patch_size_list': None,
                                    'd_model': 4, 'd_ff': 64, 'residual_connection': True, 'use_instance_scale': True,
                                    'batch_norm': False}],
        'stid': [STID, {'node_dim': 32, 'embed_dim': 1024, 'input_dim': 1, 'num_layer': 1, 'if_node': True}],
        'stnorm': [STNorm, {'tnorm_bool': True, 'snorm_bool': True,
                            'channels': 16, 'kernel_size': 2, 'blocks': 1, 'layers': 2}],
        'magnet': [MAGNet, {'label_window_size': train_ds.input_window_size, 'conv2d_in_channels': 1,
                            'residual_channels': 32, 'conv_channels': 32, 'skip_channels': 4, 'end_channels': 128,
                            'node_dim': 40, 'tanhalpha': 3.0, 'static_feat': None, 'dilation_exponential': 1,
                            'kernel_size': 7, 'gcn_depth': 2, 'gcn_true': False, 'propalpha': 0.05,
                            'layer_norm_affline': True, 'buildA_true': True, 'predefined_A': None, 'dropout': 0.3}],
        'gwn': [GraphWaveNet, {'out_dim': 1, 'supports': None, 'gcn_bool': True, 'addaptadj': True,
                               'aptinit': None, 'in_dim': 1, 'residual_channels': 32, 'dilation_channels': 32,
                               'skip_channels': 256, 'end_channels': 512, 'kernel_size': 2,
                               'blocks': 1, 'layers': 2, 'dropout': 0.3}],
        'fgnn': [FourierGNN, {'embed_size': 128, 'hidden_size': 256, 'hard_thresholding_fraction': 1,
                              'hidden_size_factor': 1, 'sparsity_threshold': 0.01}],

        'gain': [GAIN, {'gat_hidden_size': 64, 'gat_nhead': 128, 'gru_hidden_size': 8, 'gru_num_layers': 1,
                    'cnn_kernel_size': 3, 'cnn_out_channels': 16, 'highway_window_size': 10, 'dropout_rate': 0.05}],

        'coat': [COAT, {'mode': 'dr', 'activation': 'relu', 'use_instance_scale': False, 'dropout_rate': 0.05}],

        'codr': [CoDR, {'hidden_size': 32, 'activation': 'tanh', 'dropout_rate': 0., 'fluctuate_window_size': 2}],

        'cabin': [Cabin, {
            'ex_retain_window_size': train_ds.input_window_size // 2,
            'hidden_size': 32, 'use_activation': True,
            'mode': 'only_target',  # data_first | learning_first | only_target
            'use_temporal_softmax': True,
            'use_feature_wise_softmax': True,
            'use_sample_softmax': True
        }],
    }


    # model_cls, user_args = ts_modeler[model_key]

    model_cls, user_args = ts_modeler['gru']

    common_ds_args = get_common_kwargs(model_cls.__init__, train_ds.__dict__)
    combined_args = {**common_ds_args, **user_args}
    model = model_cls(**combined_args)

    model = covert_weight_types(model, torch_float_type)
    print(get_model_info(model))

    model_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(model_params, lr=0.0001, weight_decay=0.)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.996)
    stopper = EarlyStop(patience=7, delta=0.06, mode='rel')

    criterion = MSE()
    evaluator = Evaluator(['MSE', 'MAE', 'CV-RMSE', 'R2', 'PCC'])

    trainer = Trainer(get_device(model_device), model, is_initial_weights=True,
                      optimizer=optimizer, lr_scheduler=lr_scheduler, stopper=stopper,
                      criterion=criterion, evaluator=evaluator,
                      scaler=scaler)
    print(trainer)

    batch_size = 32
    trainer.fit(train_ds, val_ds,
                epoch_range=(1, 2000), batch_size=batch_size, shuffle=True,
                verbose=2)

    if test_ds is not None:
        results = trainer.evaluate(test_ds, batch_size, None, False, is_online=False)
        # y_pred, y_true = trainer.predict(test_ds, batch_size)
        # y_true = y_true.cpu().detach().numpy().reshape(-1)
        # y_pred = y_pred.cpu().detach().numpy().reshape(-1)
        # model_name = model.__class__.__name__
        # os.makedirs(f'./result/{model_name}', exist_ok=True)
        # np.save(f'./result/{model_name}/pred', y_pred)
        # np.save(f'./result/{model_name}/true', y_true)
        print('test {}'.format(results))
    elif val_ds is not None:
        results = trainer.evaluate(val_ds, batch_size, None, False, is_online=False)
        print('val {}'.format(results))

    print('Good luck!')


def ts_ex():
    data_root = os.path.expanduser('~/data/time_series') if os.name == 'posix' else 'D:/data/time_series'
    torch_float_type = torch.float32
    ds_device, model_device = 'cpu', 'cuda:0'

    task_config = {'ts': 'univariate', 'use_ex': True}

    # train_ds, val_ds, test_ds = prepare_smt_datasets(data_root, 'ods-sparse-1day', 10, 1, 1, 1, (0.7, 0.1, 0.2),
    #                                                  'intra', ds_device, **task_config)
    train_ds, val_ds, test_ds = prepare_smt_datasets(data_root, 'pvod-1day', 10, 1, 1, 1, (0.7, 0.1, 0.2), 'intra',
                                                     ds_device, **task_config)

    """
        Overwritable scalers and dynamic scalers. 
    """

    # overwrite_scaler = scaler_fit(StandardScale(), train_ds.ts)
    # scaler_transform(overwrite_scaler, train_ds.ts, inplace=True)
    # if val_ds is not None:
    #     val_ds.ts = scaler_transform(overwrite_scaler, val_ds.ts, inplace=True)
    # if test_ds is not None:
    #     test_ds.ts = scaler_transform(overwrite_scaler, test_ds.ts, inplace=True)

    scaler = scaler_fit(StandardScale(), train_ds.ts)  # scaler_fit(StandardScale(), train_ds.ts)
    ex_scaler = None  # scaler_fit(MinMaxScale(), train_ds.ex_ts)
    print('\n'.join([str(ds) for ds in [train_ds, val_ds, test_ds]]))

    # graph_data_filename = rf"{data_root}/energy_solar/opendata_ods032/00_extract/graph_data.json"
    #
    # graph_data_filename = rf"{data_root}\energy_solar\solener_pvod_2018_2019\00_extract\graph_data.json"
    #
    # with open(graph_data_filename, 'r') as f:
    #     graph_data = json.load(f)
    #     graph_data = dict(graph_data)

    ts_ex_modeler = {
        'arx': [ARX, {'ex_retain_window_size': train_ds.input_window_size // 2}],
        'narx-mlp': [NARXMLP, {'ex_retain_window_size': train_ds.input_window_size, 'hidden_units': [4],
                               'activation': 'linear'}],
        'narx-rnn': [NARXRNN, {'rnn_cls': 'rnn', 'hidden_size': 32, 'num_layers': 1, 'bidirectional': False,
                               'dropout_rate': 0.}],
        'dsar': [DSAR, {'ex_retain_window_size': train_ds.input_window_size // 2}],
        'dgr': [DGR, {'ex_retain_window_size': train_ds.input_window_size,
                      'rnn_cls': 'rnn', 'hidden_size': 256, 'ex_hidden_size': 32, 'num_layers': 3,
                      'bidirectional': False, 'dropout_rate': 0., 'decoder_way': 'mapping'}],
        'dgdr': [DGDR, {'dropout_rate': 0.}],
        'mvt': [MvT, {'ex_retain_window_size': train_ds.input_window_size // 2, 'dropout_rate': 0.}],
        'gainge': [GAINGE, {'gat_h_dim': 64, 'dropout_rate': 0.05, 'highway_window_size': 3}],
        'tspt': [TSPT,
                 {'ex_linear_layers': [32], 'target_linear_layers': [32], 'variable_hidden_size': 16, 'patch_len': 8,
                  'patch_stride': 2, 'patch_padding': 0, 'num_layers': 3, 'num_heads': 4, 'd_model': 64, 'dim_ff': 128,
                  'd_k': None, 'd_v': None, 'dropout_rate': 0.1, 'use_instance_scale': True}],
        'cabin': [Cabin, {'ex_retain_window_size': train_ds.input_window_size // 8,
                          'hidden_size': 8, 'use_activation': True,
                          'mode': 'data_first',  # data_first | learning_first | only_target
                          'use_temporal_softmax': True,
                          'use_feature_wise_softmax': True,
                          'use_sample_softmax': True}],
        'sitemoe': [SiteMoE, {"num_nodes": 10, 'num_experts': 32,
                              'station_embed_dim': 32,
                              'use_contrastive': True,
                              'use_moe': True,
                              'use_dynamic_routing': True,
                              'return_aux': True}]
    }

    # model_key = sys.argv[1] if len(sys.argv) > 1 else 'arx'
    #
    # if model_key not in ts_ex_modeler:
    #     print(f"Error: Model {model_key} not found in ts_modeler")
    #     return
    #
    # model_cls, user_args = ts_ex_modeler[model_key]


    model_cls, user_args = ts_ex_modeler['sitemoe']

    common_ds_args = get_common_kwargs(model_cls.__init__, train_ds.__dict__)
    combined_args = {**common_ds_args, **user_args}
    model = model_cls(**combined_args)

    model = covert_weight_types(model, torch_float_type)
    print(get_model_info(model))

    model_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(model_params, lr=0.0001, weight_decay=0.)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.996)
    stopper = EarlyStop(patience=5, delta=0.01, mode='rel')

    criterion = MSE()
    evaluator = Evaluator(['MSE', 'MAE', 'CV-RMSE', 'R2', 'PCC'])

    trainer = Trainer(get_device(model_device), model, is_initial_weights=True,
                      optimizer=optimizer, lr_scheduler=lr_scheduler, stopper=None,
                      criterion=criterion, evaluator=evaluator,
                      scaler=scaler, ex_scaler=ex_scaler)
    print(trainer)

    batch_size = 32
    trainer.fit(train_ds, val_ds,
                epoch_range=(1, 150), batch_size=batch_size, shuffle=True,
                verbose=2)

    if test_ds is not None:
        results = trainer.evaluate(test_ds, batch_size, None, False, is_online=False)
        # y_pred, y_true = trainer.predict(test_ds, batch_size)
        # y_true = y_true.cpu().detach().numpy().reshape(-1)
        # y_pred = y_pred.cpu().detach().numpy().reshape(-1)
        # model_name = model.__class__.__name__
        # os.makedirs(f'./result/{model_name}', exist_ok=True)
        # np.save(f'./result/{model_name}/pred', y_pred)
        # np.save(f'./result/{model_name}/true', y_true)
        print('test {}'.format(results))
    elif val_ds is not None:
        results = trainer.evaluate(val_ds, batch_size, None, False, is_online=False)
        print('val {}'.format(results))

    print('Good luck!')


if __name__ == '__main__':
    initial_seed(2025)
    initial_logger()

    ts()
    # ts_ex()
