"""
Custom schedulers.
"""

from __future__ import annotations

__all__ = [
    "LRScheduler",
    "PlateauCosineLRScheduler",
    "PlateauLRScheduler",
]

import math

import torch

from hbtml._types import Any, Callable


class LRScheduler(torch.optim.lr_scheduler.LRScheduler):

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        warmup: int = 0,  # step() cycle
        min_scale: float = 1e-4,
        param_group_update: Callable[[dict[str, Any], float | torch.Tensor, float], None] | None = None,
        last_epoch: int = -1,
    ) -> None:
        if warmup < 0:
            raise ValueError(f"warmup must be non-negative, got {warmup}")
        if not 0.0 <= min_scale <= 1.0:
            raise ValueError(f"min_scale must be in [0, 1], got {min_scale}")

        self.warmup = warmup
        self.min_scale = min_scale
        self.param_group_update = param_group_update

        # state
        self.scale = 1.0

        super().__init__(optimizer, last_epoch)

    def state_dict(self) -> dict[str, Any]:
        # skip the hook, which is not part of the state and not necessarily serializable
        state = super().state_dict()
        state.pop("param_group_update", None)
        return state

    @property
    def last_step(self) -> int:
        # alias, to not confuse steps with full training dataset passes
        return self.last_epoch

    @property
    def in_warmup(self) -> bool:
        return self.warmup > 0 and self.warmup > self.last_step

    @property
    def ended(self) -> bool:
        return self.scale <= self.min_scale

    def get_lr(self) -> list[float | torch.Tensor]:
        warmup = (self.last_step + 1) / self.warmup if self.in_warmup else 1.0
        return [base_lr * warmup * self.scale for base_lr in self.base_lrs]

    def step(self, *args, **kwargs) -> None:
        super().step(*args, **kwargs)

        # invoke the hook to update parameter groups
        if callable(self.param_group_update):
            for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                self.param_group_update(group, base_lr, self.scale)

    def observe(self, metric: float) -> None:
        raise NotImplementedError


class PlateauLRScheduler(LRScheduler):
    """
    Linear warmup, then multiplies the lr scale consecutively by `factor` when `observe` sees a plateau.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup: int = 0,  # step() cycle
        patience: int = 10,  # observe() cycle
        factor: float = 0.3,
        min_delta: float = 0.0,
        min_scale: float = 1e-4,
        param_group_update: Callable[[dict[str, Any], float | torch.Tensor, float], None] | None = None,
        last_epoch: int = -1,
    ) -> None:
        if not 0.0 < factor < 1.0:
            raise ValueError(f"factor must be in (0, 1), got {factor}")

        # attributes
        self.patience = max(patience, 0)
        self.factor = factor
        self.min_delta = max(min_delta, 0.0)

        # state
        self.best_metric = float("inf")
        self.num_bad = 0

        super().__init__(
            optimizer=optimizer,
            warmup=warmup,
            min_scale=min_scale,
            param_group_update=param_group_update,
            last_epoch=last_epoch,
        )

    @property
    def in_decay(self) -> bool:
        return not self.in_warmup and not self.ended

    def observe(self, metric: float) -> None:
        # no tracking during warmup or when scheduling ended
        if self.in_warmup or self.ended:
            return

        # when the metric improves beyond the min_delta, store the new best value
        if metric < self.best_metric - self.min_delta:
            self.best_metric = metric
            self.num_bad = 0
            return

        # when not improving, consider this step as bad
        self.num_bad += 1

        # if the metric has not improved during patience, reduce the lr scale
        if self.num_bad >= self.patience:
            self.scale = max(self.scale * self.factor, self.min_scale)
            self.num_bad = 0
            print(f"reduced lr scale with factor {self.factor} to {self.scale:.2e} (min {self.min_scale:.2e})")


class PlateauCosineLRScheduler(LRScheduler):
    """
    Linear warmup, followed by a constant period until plateau detected, then switching to cosine annealing (WSD style).
    The latter is constrained to half a cosine period. With a non-negative *decay_start*, the decay starts at the first
    observe() at or after that training step, even without a plateau.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup: int = 0,  # step() cycle
        patience: int = 10,  # observe() cycle
        min_delta: float = 0.0,
        decay_start: int = -1,  # step() cycle
        t_max: int = 1000,  # step() cycle
        min_scale: float = 1e-4,
        param_group_update: Callable[[dict[str, Any], float | torch.Tensor, float], None] | None = None,
        last_epoch: int = -1,
    ) -> None:
        if t_max < 1:
            raise ValueError(f"t_max must be at least 1, got {t_max}")

        # attributes
        self.patience = max(patience, 0)
        self.min_delta = max(min_delta, 0.0)
        self.decay_start = decay_start
        self.t_max = t_max

        # state
        self.best_metric = float("inf")
        self.num_bad = 0
        self.constant_end = -1
        self.decay_steps = -1

        super().__init__(
            optimizer=optimizer,
            warmup=warmup,
            min_scale=min_scale,
            param_group_update=param_group_update,
            last_epoch=last_epoch,
        )

    @property
    def in_constant(self) -> bool:
        return not self.in_warmup and self.constant_end < 0

    @property
    def in_decay(self) -> bool:
        return 0 <= self.decay_steps < self.t_max

    def step(self, *args, **kwargs) -> None:
        if self.in_decay:
            self.decay_steps += 1
            self.scale = (
                self.min_scale +
                0.5 * (1.0 - self.min_scale) * (1.0 + math.cos(math.pi * self.decay_steps / self.t_max))
            )
        elif self.decay_steps >= self.t_max:
            self.scale = self.min_scale

        super().step(*args, **kwargs)

    def observe(self, metric: float) -> None:
        # only observe during constant period
        if not self.in_constant:
            return

        # end the constant period when the decay start step is reached
        if 0 <= self.decay_start <= self.last_step:
            self.constant_end = self.last_step
            self.decay_steps = 0
            print(f"constant period ended at step {self.constant_end} (decay start {self.decay_start})")
            return

        # when the metric improves beyond the min_delta, store the new best value
        if metric < self.best_metric - self.min_delta:
            self.best_metric = metric
            self.num_bad = 0
            return

        # when not improving, consider this step as bad
        self.num_bad += 1

        # if the metric has not improved during patience, declare the constant period ended
        if self.num_bad >= self.patience:
            self.constant_end = self.last_step
            self.decay_steps = 0
            self.num_bad = 0
            print(f"constant period ended at step {self.constant_end} after patience of {self.patience}")
