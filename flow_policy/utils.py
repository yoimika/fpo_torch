from __future__ import annotations

from dataclasses import dataclass
import torch
import numpy as np

@dataclass
class RunningStats:
    count: np.ndarray
    mean: np.ndarray
    var_sum: np.ndarray
    std: np.ndarray

    @staticmethod
    def init(shape: tuple[int, ...]) -> RunningStats:
        return RunningStats(
            count=np.zeros((), dtype=np.float32),
            mean=np.zeros(shape),
            var_sum=np.zeros(shape),
            std=np.ones(shape),
        )
    
    def update(self, x: np.ndarray) -> RunningStats:
        batch_ndims = x.ndim - self.mean.ndim
        assert x.shape[batch_ndims:] == self.mean.shape == self.var_sum.shape

        new_count = self.count + np.prod(x.shape[:batch_ndims])
        diff_to_old_mean = x - self.mean
        new_mean = (
            self.mean + np.sum(diff_to_old_mean, axis=range(batch_ndims)) / new_count
        )
        new_var_sum = np.sum(
            diff_to_old_mean * (x - new_mean), axis=range(batch_ndims)
        )
        var_clipped = np.clip(new_var_sum / new_count, 1e-12, 1e12)
        return RunningStats(
            count=new_count,
            mean=new_mean,
            var_sum=new_var_sum,
            std=np.sqrt(var_clipped),
        )
    
