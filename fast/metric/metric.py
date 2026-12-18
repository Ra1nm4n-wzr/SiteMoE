#!/usr/bin/env python
# encoding: utf-8

"""

    Streaming aggregated metrics for large-scale dataset evaluation.
    The global metric values are calculated by aggregating batchify mediate updates.

    This also provides global evaluation with streaming aggregation.

    Note: The assert statement checks are removed to avoid unnecessary overhead in the call method.

"""

import torch
import numpy as np
import torch.nn.functional as F

from abc import abstractmethod, ABC
from typing import Optional


class AbstractMetric(ABC):
    """
        Abstract class for streaming aggregated metrics.
    """

    @abstractmethod
    def __call__(self, *args, **kwargs) -> torch.Tensor:
        pass

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        pass

    @abstractmethod
    def compute(self):
        pass


class MSE(AbstractMetric):
    """
        Mean Squared Error (MSE). This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_squared_errors: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            MSE. Element-wise metrics.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
            :return             MSE value.
        """

        # The assert statement checks are removed to avoid unnecessary overhead in the call method.
        # assert prediction.shape == real.shape, 'preds tensor and real tensor must have the same shape'

        if mask is not None:
            # The assert statement checks are removed to avoid unnecessary overhead in the call method.
            # assert real.shape == mask.shape, 'real tensor and mask tensor must have the same shape'

            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2
        mse = squared_errors.mean()

        return mse

    def reset(self):
        self.sum_squared_errors = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2

        self.sum_squared_errors += squared_errors.sum().detach().item()
        self.total_samples += real.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Mean Squared Error (MSE)
        """
        if self.total_samples == 0:
            return 0.0
        return self.sum_squared_errors / self.total_samples


class MAE(AbstractMetric):
    """
        Mean Absolute Error (MAE). This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_absolute_errors: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            MAE. Element-wise metrics.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        absolute_errors = (prediction - real).abs()
        mae = absolute_errors.mean()

        return mae

    def reset(self):
        self.sum_absolute_errors = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        absolute_errors = torch.abs(prediction - real)

        self.sum_absolute_errors += absolute_errors.sum().detach().item()
        self.total_samples += prediction.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Mean Absolute Error (MAE)
        """
        if self.total_samples == 0:
            return 0.0
        return self.sum_absolute_errors / self.total_samples


class MRE(AbstractMetric):
    """
        Mean Relative Error (MRE). This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).

        Division by zero is not explicitly handled; users should ensure real values are non-zero.
        This metric is not fitted for datasets with zero or near-zero real values.

    """

    def __init__(self):
        self.sum_relative_errors: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            MRE. Element-wise metrics.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
            :return:            MRE value.
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        relative_errors = ((prediction - real) / real).abs()
        mre = relative_errors.mean()

        return mre

    def reset(self):
        self.sum_relative_errors = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        relative_errors = ((prediction - real) / real).abs()

        self.sum_relative_errors += relative_errors.sum().detach().item()
        self.total_samples += prediction.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Mean Relative Error (MRE)
        """
        if self.total_samples == 0:
            return 0.0
        return self.sum_relative_errors / self.total_samples


class RMSE(AbstractMetric):
    """
        Root Mean Squared Error (RMSE). This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_squared_errors: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            RMSE. Element-wise metrics.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
            :return: RMSE value.
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2
        rmse = squared_errors.mean().sqrt()

        return rmse

    def reset(self):
        self.sum_squared_errors: float = 0.0
        self.total_samples: int = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2

        self.sum_squared_errors += squared_errors.sum().detach().item()
        self.total_samples += real.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Root Mean Squared Error (RMSE)
        """
        if self.total_samples == 0:
            return 0.0
        rmse = (self.sum_squared_errors / self.total_samples) ** 0.5

        return rmse


class MAPE(AbstractMetric):
    """
        Mean Absolute Percentage Error (MAPE). This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_absolute_percentage_errors: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            MAPE. Element-wise metrics.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
            :return:            MAPE value.
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        absolute_percentage_errors = ((prediction - real) / real).abs()
        mape = absolute_percentage_errors.mean()

        return mape

    def reset(self):
        self.sum_absolute_percentage_errors: float = 0.0
        self.total_samples: int = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """
        assert prediction.shape == real.shape, 'preds and real must have the same shape'

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        absolute_percentage_errors = ((prediction - real) / real).abs()

        self.sum_absolute_percentage_errors += absolute_percentage_errors.sum().detach().item()
        self.total_samples += prediction.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Mean Absolute Percentage Error (MAPE)
        """

        if self.total_samples == 0:
            return 0.0
        return self.sum_absolute_percentage_errors / self.total_samples


class SMAPE(AbstractMetric):
    """
        Symmetric Mean Absolute Percentage Error (sMAPE). This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_ape: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            sMAPE. Element-wise metrics.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        symmetric_ape = ((real - prediction) / (real + prediction)).abs()
        smape = symmetric_ape.mean()

        return smape

    def reset(self):
        self.sum_ape = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        symmetric_ape = ((real - prediction) / (real + prediction)).abs()

        self.sum_ape += symmetric_ape.sum().detach().item()
        self.total_samples += prediction.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Symmetric Mean Absolute Percentage Error (SMAPE)
        """
        if self.total_samples == 0:
            return 0.0
        smape = (self.sum_ape / self.total_samples) * 2

        return smape


class CVRMSE(AbstractMetric):
    """
        Streaming aggregated coefficient of variation of RMSE (CV-RMSE).
        This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_squared_errors: float = 0.0
        self.sum_real_values: float = 0.0
        self.total_samples: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            CV-RMSE value.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        rmse = ((prediction - real) ** 2).mean().sqrt()
        cvrmse = rmse / real.mean()

        return cvrmse

    def reset(self):
        self.sum_squared_errors = 0.0
        self.sum_real_values = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Update the metric with a batch of predictions and targets.

            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
        """
        assert prediction.shape == real.shape, 'preds and real must have the same shape'

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2

        self.sum_squared_errors += squared_errors.sum().detach().item()
        self.sum_real_values += real.sum().detach().item()
        self.total_samples += real.numel()

    def compute(self) -> float:
        """
            :return: Aggregated Coefficient of Variation of RMSE (CV-RMSE)
        """
        if self.total_samples == 0:
            return 0.0
        mean_real = self.sum_real_values / self.total_samples
        rmse = (self.sum_squared_errors / self.total_samples) ** 0.5
        cvrmse = rmse / mean_real

        return cvrmse


class RAE(AbstractMetric):
    """
        Relative Absolute Error (RAE). Computes the sum of absolute errors
        relative to the sum of absolute deviations from the mean of the actual values.

        Streaming aggregated RAE.
        This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_abs_errors: float = 0.0
        self.sum_abs_deviation: float = 0.0
        self.targets = []

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            RAE. Element-wise metrics.
            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
            :return: RAE value.
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        abs_errors = (real - prediction).abs()
        abs_deviation = (real - real.mean()).abs()
        rae = abs_errors.sum() / abs_deviation.sum()
        return rae

    def reset(self):
        self.sum_abs_errors = 0.0
        self.sum_abs_deviation = 0.0
        self.targets = []   # memory-consuming for large-scale dataset

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        abs_errors = (prediction - real).abs()
        self.sum_abs_errors += abs_errors.sum().detach().item()

        self.targets.append(real.detach())

    def compute(self) -> float:
        if not self.targets:
            return 0.0

        all_targets = torch.cat(self.targets)
        mean_real = all_targets.mean()
        abs_deviation = torch.abs(all_targets - mean_real)
        self.sum_abs_deviation = abs_deviation.sum().item()

        if self.sum_abs_deviation == 0:
            return 0.0  # or float('inf') depending on how you want to handle perfect constancy

        return self.sum_abs_errors / self.sum_abs_deviation


class RSE(AbstractMetric):
    """
        Relative Squared Error (RSE). Computes the sum of squared errors
        relative to the sum of squared deviations from the mean of the actual values.
        Streaming aggregated RSE.

        This class supports both element-wise evaluation,
        and batch-wise aggregated evaluation on large-scale dataset (prediction values and real values).
    """

    def __init__(self):
        self.sum_squared_errors: float = 0.0
        self.sum_squared_deviation: float = 0.0
        self.targets = []
        self.mean: float = 0.0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            RSE. Element-wise metrics.
            :param prediction:  predicted values (1d, 2d, or 3d torch tensor).
            :param real:        real values (1d, 2d, or 3d torch tensor).
            :param mask:        mask tensor (1d, 2d, or 3d torch tensor).
            :return: RSE value.
        """

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (real - prediction) ** 2
        squared_deviation = (real - real.mean()) ** 2
        rse = squared_errors.sum() / squared_deviation.sum()
        return rse

    def reset(self):
        self.sum_squared_errors = 0.0
        self.sum_squared_deviation = 0.0
        self.targets = []   # memory-consuming for large-scale dataset
        self.mean: float = 0.0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2
        self.sum_squared_errors += squared_errors.sum().detach().item()

        self.targets.append(real.detach())

    def compute(self) -> float:
        if not self.targets:
            return 0.0

        all_targets = torch.cat(self.targets)
        mean_real = all_targets.mean()
        squared_deviation = (all_targets - mean_real) ** 2
        self.sum_squared_deviation = squared_deviation.sum().item()

        if self.sum_squared_deviation == 0:
            return 0.0  # or float('inf') depending on how you want to handle perfect constancy

        return self.sum_squared_errors / self.sum_squared_deviation


class R2(AbstractMetric):
    """
    R-squared (coefficient of determination).
    Measures the proportion of variance in the target variable that is predictable from the independent variables.

    Supports element-wise calculation and streaming/batch-wise aggregation.
    """

    def __init__(self):
        self.sum_squared_errors: float = 0.0
        self.sum_squared_deviation: float = 0.0
        self.targets = []

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        R^2. Element-wise metric.
        :param prediction: predicted values.
        :param real:       actual values.
        :param mask:       optional mask tensor.
        :return: R^2 score (scalar tensor).
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (real - prediction) ** 2
        squared_deviation = (real - real.mean()) ** 2

        if squared_deviation.sum() == 0:
            return torch.tensor(0.0)  # or float('nan') for undefined

        r2 = 1 - squared_errors.sum() / squared_deviation.sum()
        return r2

    def reset(self):
        self.sum_squared_errors = 0.0
        self.sum_squared_deviation = 0.0
        self.targets = []   # memory-consuming for large-scale dataset

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        squared_errors = (prediction - real) ** 2
        self.sum_squared_errors += squared_errors.sum().detach().item()
        self.targets.append(real.detach())

    def compute(self) -> float:
        if not self.targets:
            return 0.0

        all_targets = torch.cat(self.targets)
        mean_real = all_targets.mean()
        squared_deviation = (all_targets - mean_real) ** 2
        self.sum_squared_deviation = squared_deviation.sum().item()

        if self.sum_squared_deviation == 0:
            return 0.0  # or float('nan') if variance is zero

        return 1 - self.sum_squared_errors / self.sum_squared_deviation


class SDRE(AbstractMetric):
    """
        Standard Deviation of Relative Errors (SDRE).
        Calculates standard deviation in a streaming fashion (no storage of intermediate values).
    """

    def __init__(self):
        self.n: int = 0
        self.mean: float = 0.0
        self.M2: float = 0.0  # Sum of squares of differences from the current mean

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            Element-wise SDRE (not aggregated).
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        epsilon = 1e-8
        relative_errors = (prediction - real) / (real + epsilon)
        return torch.std(relative_errors)

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.M2 = 0.0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
            Streaming update using Welford’s algorithm for standard deviation.
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        epsilon = 1e-8
        relative_errors = ((prediction - real) / (real + epsilon)).detach().flatten()

        for x in relative_errors:
            self.n += 1
            delta = x.item() - self.mean
            self.mean += delta / self.n
            delta2 = x.item() - self.mean
            self.M2 += delta * delta2

    def compute(self) -> float:
        """
            Final computation of streaming SDRE.
        """
        if self.n < 2:
            return 0.0
        variance = self.M2 / (self.n - 1)
        return variance ** 0.5


class PCC(AbstractMetric):
    """
    Streaming Pearson Correlation Coefficient (PCC).
    Supports minibatch updates and full-batch one-shot computation.

    Maintains running sums to compute covariance and variances without
    storing all samples.
    """

    def __init__(self):
        self.total_samples = 0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_x2 = 0.0
        self.sum_y2 = 0.0
        self.sum_xy = 0.0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
            PCC. Element-wise metrics.
            :param prediction:  Predicted values (1d, 2d, or 3d torch tensor)
            :param real:        Real values (1d, 2d, or 3d torch tensor)
            :param mask:        Mask indicator of real values (1d, 2d, or 3d torch tensor)
            :return:           PCC value as torch.Tensor
        """
        # mask = ((real != 0) & (prediction != 0)) & mask   # remove zero values in real tensor
        prediction = prediction[mask]
        real = real[mask]
        numerator = (prediction - prediction.mean()) * (real - real.mean())
        denominator = (prediction - prediction.mean()).pow(2).sum().sqrt() * (real - real.mean()).pow(2).sum().sqrt()

        return (numerator / denominator).sum() / mask.sum()

    def reset(self):
        """
        Reset internal accumulators.

        Initializes counts and sums for x, y, x^2, y^2, and xy.
        """
        self.total_samples = 0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_x2 = 0.0
        self.sum_y2 = 0.0
        self.sum_xy = 0.0

    def update(self, prediction: torch.Tensor, real: torch.Tensor, mask: torch.Tensor = None):
        """
        Accumulate statistics from a new batch.

        :param prediction: Predicted values (1d, 2d, or 3d tensor)
        :param real:       Real values (same shape as prediction)
        :param mask:       Optional mask tensor (same shape) to select valid entries
        """
        # Apply mask if provided
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        # Update counters and sums
        self.sum_x += prediction.sum().detach()
        self.sum_y += real.sum().detach()
        self.sum_x2 += (prediction * prediction).sum().detach()
        self.sum_y2 += (real * real).sum().detach()
        self.sum_xy += (prediction * real).sum().detach()
        self.total_samples += prediction.numel()

    def compute(self) -> torch.Tensor:
        """
        Compute the Pearson Correlation Coefficient using accumulated sums.

        :return: PCC value as torch.Tensor
        """
        if self.total_samples == 0:
            # No samples, return zero correlation
            return torch.tensor(0.0)

        # Compute covariance and variances
        cov_xy = self.sum_xy - (self.sum_x * self.sum_y) / self.total_samples
        var_x = self.sum_x2 - (self.sum_x ** 2) / self.total_samples
        var_y = self.sum_y2 - (self.sum_y ** 2) / self.total_samples

        denominator = (var_x * var_y).sqrt()

        return cov_xy / denominator


class Accuracy(AbstractMetric):
    """
        准确率 (Accuracy) - 分类正确的样本比例

        支持二分类和多分类任务
    """

    def __init__(self):
        self.correct_count: int = 0
        self.total_count: int = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算批次准确率

            :param prediction: 预测值 [batch_size, num_classes] 或 [batch_size]
            :param real: 真实标签 [batch_size]
            :param mask: 可选的掩码
            :return: 准确率 (0-1)
        """
        # 如果 prediction 是 logits，取 argmax
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        correct = (prediction == real).float()
        accuracy = correct.mean()

        return accuracy

    def reset(self):
        self.correct_count = 0
        self.total_count = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新累积统计
        """
        # 如果 prediction 是 logits，取 argmax
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        self.correct_count += (prediction == real).sum().item()
        self.total_count += real.numel()

    def compute(self) -> float:
        """
            计算全局准确率
        """
        if self.total_count == 0:
            return 0.0
        return self.correct_count / self.total_count


class Precision(AbstractMetric):
    """
        精确率 (Precision) - TP / (TP + FP)

        支持二分类和多分类（macro/micro平均）
    """

    def __init__(self, num_classes: int = 2, average: str = 'binary'):
        """
            : param num_classes: 类别数量
            :param average: 'binary' (二分类), 'macro' (宏平均), 'micro' (微平均)
        """
        self.num_classes = num_classes
        self.average = average

        self.tp = torch.zeros(num_classes)  # True Positives
        self.fp = torch.zeros(num_classes)  # False Positives

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算批次精确率
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        tp = torch.zeros(self.num_classes)
        fp = torch.zeros(self.num_classes)

        for c in range(self.num_classes):
            tp[c] = ((prediction == c) & (real == c)).sum()
            fp[c] = ((prediction == c) & (real != c)).sum()

        if self.average == 'binary':
            precision = tp[1] / (tp[1] + fp[1] + 1e-10)
        elif self.average == 'macro':
            precision = (tp / (tp + fp + 1e-10)).mean()
        elif self.average == 'micro':
            precision = tp.sum() / (tp.sum() + fp.sum() + 1e-10)
        else:
            precision = tp / (tp + fp + 1e-10)

        return precision

    def reset(self):
        self.tp = torch.zeros(self.num_classes)
        self.fp = torch.zeros(self.num_classes)

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新混淆矩阵统计
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        for c in range(self.num_classes):
            self.tp[c] += ((prediction == c) & (real == c)).sum().item()
            self.fp[c] += ((prediction == c) & (real != c)).sum().item()

    def compute(self) -> float:
        """
            计算全局精确率
        """
        if self.average == 'binary':
            return (self.tp[1] / (self.tp[1] + self.fp[1] + 1e-10)).item()
        elif self.average == 'macro':
            return (self.tp / (self.tp + self.fp + 1e-10)).mean().item()
        elif self.average == 'micro':
            return (self.tp.sum() / (self.tp.sum() + self.fp.sum() + 1e-10)).item()
        else:
            return (self.tp / (self.tp + self.fp + 1e-10)).tolist()


class Recall(AbstractMetric):
    """
        召回率 (Recall) - TP / (TP + FN)

        也称为灵敏度 (Sensitivity) 或真正例率 (TPR)
    """

    def __init__(self, num_classes: int = 2, average: str = 'binary'):
        """
            :param num_classes: 类别数量
            :param average: 'binary', 'macro', 'micro'
        """
        self.num_classes = num_classes
        self.average = average

        self.tp = torch.zeros(num_classes)
        self.fn = torch.zeros(num_classes)  # False Negatives

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算批次召回率
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        tp = torch.zeros(self.num_classes)
        fn = torch.zeros(self.num_classes)

        for c in range(self.num_classes):
            tp[c] = ((prediction == c) & (real == c)).sum()
            fn[c] = ((prediction != c) & (real == c)).sum()

        if self.average == 'binary':
            recall = tp[1] / (tp[1] + fn[1] + 1e-10)
        elif self.average == 'macro':
            recall = (tp / (tp + fn + 1e-10)).mean()
        elif self.average == 'micro':
            recall = tp.sum() / (tp.sum() + fn.sum() + 1e-10)
        else:
            recall = tp / (tp + fn + 1e-10)

        return recall

    def reset(self):
        self.tp = torch.zeros(self.num_classes)
        self.fn = torch.zeros(self.num_classes)

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新统计
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        for c in range(self.num_classes):
            self.tp[c] += ((prediction == c) & (real == c)).sum().item()
            self.fn[c] += ((prediction != c) & (real == c)).sum().item()

    def compute(self) -> float:
        """
            计算全局召回率
        """
        if self.average == 'binary':
            return (self.tp[1] / (self.tp[1] + self.fn[1] + 1e-10)).item()
        elif self.average == 'macro':
            return (self.tp / (self.tp + self.fn + 1e-10)).mean().item()
        elif self.average == 'micro':
            return (self.tp.sum() / (self.tp.sum() + self.fn.sum() + 1e-10)).item()
        else:
            return (self.tp / (self.tp + self.fn + 1e-10)).tolist()


class F1Score(AbstractMetric):
    """
        F1 分数 - Precision 和 Recall 的调和平均

        F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """

    def __init__(self, num_classes: int = 2, average: str = 'binary'):
        """
            :param num_classes: 类别数量
            :param average: 'binary', 'macro', 'micro'
        """
        self.num_classes = num_classes
        self.average = average

        self.tp = torch.zeros(num_classes)
        self.fp = torch.zeros(num_classes)
        self.fn = torch.zeros(num_classes)

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算批次 F1 分数
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        tp = torch.zeros(self.num_classes)
        fp = torch.zeros(self.num_classes)
        fn = torch.zeros(self.num_classes)

        for c in range(self.num_classes):
            tp[c] = ((prediction == c) & (real == c)).sum()
            fp[c] = ((prediction == c) & (real != c)).sum()
            fn[c] = ((prediction != c) & (real == c)).sum()

        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)

        if self.average == 'binary':
            return f1[1]
        elif self.average == 'macro':
            return f1.mean()
        elif self.average == 'micro':
            precision_micro = tp.sum() / (tp.sum() + fp.sum() + 1e-10)
            recall_micro = tp.sum() / (tp.sum() + fn.sum() + 1e-10)
            return 2 * (precision_micro * recall_micro) / (precision_micro + recall_micro + 1e-10)
        else:
            return f1

    def reset(self):
        self.tp = torch.zeros(self.num_classes)
        self.fp = torch.zeros(self.num_classes)
        self.fn = torch.zeros(self.num_classes)

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新统计
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        for c in range(self.num_classes):
            self.tp[c] += ((prediction == c) & (real == c)).sum().item()
            self.fp[c] += ((prediction == c) & (real != c)).sum().item()
            self.fn[c] += ((prediction != c) & (real == c)).sum().item()

    def compute(self) -> float:
        """
            计算全局 F1 分数
        """
        precision = self.tp / (self.tp + self.fp + 1e-10)
        recall = self.tp / (self.tp + self.fn + 1e-10)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-10)

        if self.average == 'binary':
            return f1[1].item()
        elif self.average == 'macro':
            return f1.mean().item()
        elif self.average == 'micro':
            precision_micro = self.tp.sum() / (self.tp.sum() + self.fp.sum() + 1e-10)
            recall_micro = self.tp.sum() / (self.tp.sum() + self.fn.sum() + 1e-10)
            return (2 * (precision_micro * recall_micro) / (precision_micro + recall_micro + 1e-10)).item()
        else:
            return f1.tolist()


class AUC(AbstractMetric):
    """
        ROC 曲线下面积 (Area Under ROC Curve)

        需要存储所有预测概率和标签来计算，适合二分类任务
    """

    def __init__(self):
        self.predictions = []
        self.targets = []

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            注意:  单批次无法计算真实 AUC，返回近似值
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        # 如果是 logits，转换为概率
        if prediction.dim() > 1:
            prediction = torch.softmax(prediction, dim=-1)[:, 1]  # 取正类概率

        # 简单排序近似
        sorted_indices = torch.argsort(prediction, descending=True)
        sorted_targets = real[sorted_indices]

        n_pos = (sorted_targets == 1).sum()
        n_neg = (sorted_targets == 0).sum()

        if n_pos == 0 or n_neg == 0:
            return torch.tensor(0.5)

        # 近似 AUC (真实计算需要所有样本)
        ranks = torch.arange(1, len(sorted_targets) + 1, device=prediction.device)
        auc_approx = ((sorted_targets == 1).float() * ranks).sum() / n_pos
        auc_approx = (auc_approx - (n_pos + 1) / 2) / n_neg

        return auc_approx

    def reset(self):
        self.predictions = []
        self.targets = []

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            存储预测和标签
        """
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        # 如果是 logits，转换为概率
        if prediction.dim() > 1:
            prediction = torch.softmax(prediction, dim=-1)[:, 1]

        self.predictions.append(prediction.detach().cpu())
        self.targets.append(real.detach().cpu())

    def compute(self) -> float:
        """
            计算全局 AUC (使用 sklearn)
        """
        if len(self.predictions) == 0:
            return 0.5

        predictions = torch.cat(self.predictions).numpy()
        targets = torch.cat(self.targets).numpy()

        try:
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(targets, predictions)
        except ImportError:
            # 如果没有 sklearn，使用简单实现
            return self._compute_auc_manual(predictions, targets)

    def _compute_auc_manual(self, predictions, targets):
        """
            手动计算 AUC (不依赖 sklearn)
        """
        # 按预测概率排序
        sorted_indices = np.argsort(predictions)[::-1]
        sorted_targets = targets[sorted_indices]

        n_pos = (sorted_targets == 1).sum()
        n_neg = (sorted_targets == 0).sum()

        if n_pos == 0 or n_neg == 0:
            return 0.5

        # 计算 AUC
        tp_cumsum = np.cumsum(sorted_targets == 1)
        fp_cumsum = np.cumsum(sorted_targets == 0)

        tpr = tp_cumsum / n_pos
        fpr = fp_cumsum / n_neg

        # 梯形法则计算面积
        auc = np.trapz(tpr, fpr)

        return float(auc)


class ConfusionMatrix(AbstractMetric):
    """
        混淆矩阵 (Confusion Matrix)

        存储并计算完整的混淆矩阵
    """

    def __init__(self, num_classes: int = 2):
        """
            :param num_classes: 类别数量
        """
        self.num_classes = num_classes
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            返回当前批次的混淆矩阵
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        batch_matrix = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long)

        for t, p in zip(real.view(-1), prediction.view(-1)):
            batch_matrix[t.long(), p.long()] += 1

        return batch_matrix

    def reset(self):
        self.matrix = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long)

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新混淆矩阵
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        for t, p in zip(real.view(-1), prediction.view(-1)):
            self.matrix[t.long(), p.long()] += 1

    def compute(self) -> np.ndarray:
        """
            返回累积的混淆矩阵
        """
        return self.matrix.numpy()


class FalsePositiveRate(AbstractMetric):
    """
        假正例率 (False Positive Rate) - FP / (FP + TN)

        也称为误报率，异常检测中的重要指标
    """

    def __init__(self):
        self.fp = 0
        self.tn = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算批次 FPR
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        fp = ((prediction == 1) & (real == 0)).sum()
        tn = ((prediction == 0) & (real == 0)).sum()

        fpr = fp / (fp + tn + 1e-10)
        return fpr

    def reset(self):
        self.fp = 0
        self.tn = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新统计
        """
        if prediction.dim() > 1 and prediction.shape[-1] > 1:
            prediction = prediction.argmax(dim=-1)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        self.fp += ((prediction == 1) & (real == 0)).sum().item()
        self.tn += ((prediction == 0) & (real == 0)).sum().item()

    def compute(self) -> float:
        """
            计算全局 FPR
        """
        if self.fp + self.tn == 0:
            return 0.0
        return self.fp / (self.fp + self.tn)


class FocalLoss(AbstractMetric):
    """
        Focal Loss for Binary Classification with Numerical Stability

        专门用于处理类别不平衡的二分类任务，特别适合异常检测。

        论文: "Focal Loss for Dense Object Detection" (Lin et al., 2017)

        改进:
        - 添加数值稳定性检查
        - 添加梯度裁剪选项
        - 添加调试模式
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 reduction: str = 'mean',
                 eps: float = 1e-7,
                 clip_value: float = None,
                 debug: bool = False):
        """
            初始化 Focal Loss

            :param alpha: 正样本权重因子 (0-1)
            :param gamma: 聚焦参数 (>=0)
            :param reduction: 'mean', 'sum', 'none'
            :param eps: 数值稳定性常数，防止 log(0)
            :param clip_value: 梯度裁剪值（如果不为 None）
            :param debug:  是否开启调试模式
        """
        super().__init__()
        assert 0 <= alpha <= 1, "alpha must be in [0, 1]"
        assert gamma >= 0, "gamma must be non-negative"
        assert reduction in ['mean', 'sum', 'none'], "reduction must be 'mean', 'sum', or 'none'"

        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.eps = eps
        self.clip_value = clip_value
        self.debug = debug

        # 用于流式聚合
        self.sum_loss = 0.0
        self.total_samples = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算 Focal Loss (批次级别)

            :param prediction: 模型输出 logits [batch_size] 或 [batch_size, 1]
            :param real: 真实标签 [batch_size] (0 或 1)
            :param mask: 可选的掩码 [batch_size]
            :return:  Focal Loss 值
        """
        # ========== 1. 输入验证和预处理 ==========
        # 确保 prediction 是 1D
        if prediction.dim() > 1:
            prediction = prediction.squeeze(-1)

        # 确保 real 是 float 类型
        real = real.float()

        # 应用掩码
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        # 检查是否有样本
        if prediction.numel() == 0:
            if self.debug:
                print("⚠️  Warning: Empty batch after masking!")
            return torch.tensor(0.0, device=prediction.device)

        # ========== 2. 数值稳定性检查 ==========
        # 检查输入是否包含 NaN 或 Inf
        if torch.isnan(prediction).any():
            if self.debug:
                print(f"❌ ERROR: prediction contains NaN!")
                print(f"  NaN count: {torch.isnan(prediction).sum().item()}")
            # 替换 NaN 为 0
            prediction = torch.nan_to_num(prediction, nan=0.0)

        if torch.isinf(prediction).any():
            if self.debug:
                print(f"❌ ERROR:  prediction contains Inf!")
                print(f"  Inf count:  {torch.isinf(prediction).sum().item()}")
            # 裁剪极端值
            prediction = torch.clamp(prediction, min=-100, max=100)

        if torch.isnan(real).any():
            if self.debug:
                print(f"❌ ERROR: real contains NaN!")
            raise ValueError("Real labels contain NaN values!")

        # 检查标签是否只包含 0 和 1
        if not torch.all((real == 0) | (real == 1)):
            if self.debug:
                print(f"❌ ERROR: real contains values other than 0 or 1!")
                print(f"  Unique values: {torch.unique(real)}")
            raise ValueError("Real labels must be binary (0 or 1)")

        # ========== 3. 计算 BCE loss ==========
        # 使用数值稳定的 BCE
        bce_loss = F.binary_cross_entropy_with_logits(
            prediction, real, reduction='none'
        )

        # 检查 BCE loss
        if torch.isnan(bce_loss).any():
            if self.debug:
                print(f"❌ ERROR: bce_loss contains NaN!")
                print(f"  prediction range: [{prediction.min():.4f}, {prediction.max():.4f}]")
                print(f"  real unique:  {torch.unique(real)}")
            # 尝试手动计算更稳定的 BCE
            probs = torch.sigmoid(prediction)
            probs = torch.clamp(probs, self.eps, 1 - self.eps)
            bce_loss = -(real * torch.log(probs) + (1 - real) * torch.log(1 - probs))

        # ========== 4. 计算预测概率 ==========
        probs = torch.sigmoid(prediction)

        # 裁剪概率到 [eps, 1-eps] 防止数值问题
        probs = torch.clamp(probs, self.eps, 1 - self.eps)

        # ========== 5. 计算 p_t (正确分类的概率) ==========
        # 如果 real=1, p_t=probs; 如果 real=0, p_t=1-probs
        p_t = probs * real + (1 - probs) * (1 - real)

        # 确保 p_t 在有效范围内
        p_t = torch.clamp(p_t, self.eps, 1 - self.eps)

        # ========== 6. 计算 alpha_t (类别权重) ==========
        alpha_t = self.alpha * real + (1 - self.alpha) * (1 - real)

        # ========== 7. 计算 Focal Loss ==========
        # focal_weight = alpha_t * (1 - p_t)^gamma
        focal_weight = alpha_t * torch.pow(1 - p_t, self.gamma)

        # 检查 focal_weight
        if torch.isnan(focal_weight).any() or torch.isinf(focal_weight).any():
            if self.debug:
                print(f"❌ ERROR: focal_weight contains NaN or Inf!")
                print(f"  p_t range: [{p_t.min():.4f}, {p_t.max():.4f}]")
                print(f"  (1-p_t) range: [{(1 - p_t).min():.10f}, {(1 - p_t).max():.4f}]")
                print(f"  gamma:  {self.gamma}")
            focal_weight = torch.nan_to_num(focal_weight, nan=0.0, posinf=1e6, neginf=0.0)

        # 计算最终损失
        focal_loss = focal_weight * bce_loss

        # ========== 8. 梯度裁剪（可选） ==========
        if self.clip_value is not None:
            focal_loss = torch.clamp(focal_loss, 0, self.clip_value)

        # ========== 9. 最终检查 ==========
        if torch.isnan(focal_loss).any():
            if self.debug:
                print(f"❌ ERROR: Final focal_loss contains NaN!")
                print(f"  focal_weight range: [{focal_weight.min():.4f}, {focal_weight.max():.4f}]")
                print(f"  bce_loss range: [{bce_loss.min():.4f}, {bce_loss.max():.4f}]")
            # 替换 NaN 为 0
            focal_loss = torch.nan_to_num(focal_loss, nan=0.0)

        # ========== 10. 聚合 ==========
        if self.reduction == 'mean':
            result = focal_loss.mean()
        elif self.reduction == 'sum':
            result = focal_loss.sum()
        else:  # 'none'
            result = focal_loss

        # 最终结果检查
        if torch.isnan(result):
            if self.debug:
                print(f"❌ ERROR: Final result is NaN!")
                print(f"  focal_loss:  {focal_loss}")
            return torch.tensor(0.0, device=prediction.device)

        if self.debug and torch.isnan(result).any():
            print(f"📊 Debug Info:")
            print(f"  Batch size: {prediction.shape[0]}")
            print(f"  Prediction range: [{prediction.min():.4f}, {prediction.max():.4f}]")
            print(f"  Probs range: [{probs.min():.4f}, {probs.max():.4f}]")
            print(f"  Real distribution: {torch.bincount(real.long())}")
            print(f"  BCE loss: {bce_loss.mean():.4f}")
            print(f"  Focal loss: {result:. 4f}")

        return result

    def reset(self):
        """重置累积统计"""
        self.sum_loss = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新流式聚合统计
        """
        batch_loss = self.__call__(prediction, real, mask)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        if not torch.isnan(batch_loss):
            self.sum_loss += batch_loss.item() * real.numel()
            self.total_samples += real.numel()

    def compute(self) -> float:
        """
            计算全局平均 Focal Loss
        """
        if self.total_samples == 0:
            return 0.0
        return self.sum_loss / self.total_samples

class WeightedBCELoss(AbstractMetric):
    """
        Weighted Binary Cross-Entropy Loss

        标准 BCE 的加权版本，用于处理类别不平衡。

        : param pos_weight: 正样本（异常）的权重，默认为 1.0
                          计算公式: pos_weight = num_negatives / num_positives
        :param reduction: 损失的聚合方式 ('mean', 'sum', 'none')

        使用场景:
        - 类别轻度到中度不平衡 (异常样本 10%-40%)
        - 需要简单有效的权重调整
        - 比 Focal Loss 更稳定
    """

    def __init__(self, pos_weight: float = 1.0, reduction: str = 'mean'):
        """
            初始化 Weighted BCE Loss

            :param pos_weight: 正样本权重
            :param reduction: 'mean', 'sum', 'none'
        """
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight])
        self.reduction = reduction

        # 用于流式聚合
        self.sum_loss = 0.0
        self.total_samples = 0

    def __call__(self, prediction: torch.Tensor, real: torch.Tensor,
                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
            计算 Weighted BCE Loss (批次级别)

            :param prediction: 模型输出 logits [batch_size]
            :param real: 真实标签 [batch_size]
            :param mask: 可选的掩码 [batch_size]
            :return: 加权 BCE Loss
        """
        # 确保 prediction 是 1D
        if prediction.dim() > 1:
            prediction = prediction.squeeze(-1)

        # 确保 real 是 float 类型
        real = real.float()

        # 应用掩码
        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        # 将 pos_weight 移到相同设备
        if self.pos_weight.device != prediction.device:
            self.pos_weight = self.pos_weight.to(prediction.device)

        # 计算加权 BCE
        loss = F.binary_cross_entropy_with_logits(
            prediction, real,
            pos_weight=self.pos_weight,
            reduction=self.reduction
        )

        return loss

    def reset(self):
        """重置累积统计"""
        self.sum_loss = 0.0
        self.total_samples = 0

    def update(self, prediction: torch.Tensor, real: torch.Tensor,
               mask: Optional[torch.Tensor] = None):
        """
            更新流式聚合统计
        """
        batch_loss = self.__call__(prediction, real, mask)

        if mask is not None:
            prediction = prediction[mask]
            real = real[mask]

        self.sum_loss += batch_loss.item() * real.numel()
        self.total_samples += real.numel()

    def compute(self) -> float:
        """
            计算全局平均 Weighted BCE Loss
        """
        if self.total_samples == 0:
            return 0.0
        return self.sum_loss / self.total_samples