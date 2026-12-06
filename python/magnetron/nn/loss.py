# +---------------------------------------------------------------------+
# | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
# | Licensed under the Apache License, Version 2.0                      |
# |                                                                     |
# | Website : https://mariosieg.com                                     |
# | GitHub  : https://github.com/MarioSieg                              |
# | License : https://www.apache.org/licenses/LICENSE-2.0               |
# +---------------------------------------------------------------------+

from __future__ import annotations

from abc import ABC, abstractmethod

from .. import DType, Tensor


class Loss(ABC):
    """Base class for all loss functions."""

    @abstractmethod
    def __call__(self, y_hat: Tensor, y: Tensor) -> Tensor:
        raise NotImplementedError


class MSELoss(Loss):
    """Mean Squared Error Loss."""

    def __call__(self, y_hat: Tensor, y: Tensor) -> Tensor:
        d = y_hat - y
        return (d * d).mean()


class CrossEntropyLoss(Loss):
    """Cross Entropy Loss over the last dimension of the logits."""

    def __call__(self, y_hat: Tensor, y: Tensor) -> Tensor:
        z = y_hat - y_hat.amax(-1, True)
        log_probs = z - z.exp().sum(dim=-1, keepdim=True).log()
        if y.shape == y_hat.shape:
            if y.dtype != log_probs.dtype:
                y = y.cast(log_probs.dtype)
            return -(y * log_probs).sum(dim=-1).mean()
        if y.shape == y_hat.shape[:-1]:
            if not y.dtype.is_integer():
                raise TypeError(f'CrossEntropyLoss: class-index targets must have an integer dtype, got {y.dtype}')
            idx = y if y.dtype == DType.i64 else y.cast(DType.i64)
            return -log_probs.gather(-1, idx.unsqueeze(-1)).mean()
        raise ValueError(
            f'CrossEntropyLoss: targets of shape {y.shape} do not match logits of shape {y_hat.shape}. '
            f'Pass class indices of shape {y_hat.shape[:-1]} (integer dtype) or probabilities of shape {y_hat.shape}.'
        )
