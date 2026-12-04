"""Validation every N steps, early stopping and best-adapter restore.

The metric is PR-AUC of the raw fraud logit on the validation rows (higher is better). `BestWeights` keeps an
in-memory CPU copy of every trainable tensor (LoRA matrices and the `score` head), so the adapter that is saved
is the best one seen, not merely the last one. Validation rows only: the holdout is never involved.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence

import torch

from sentinel.protocol import EARLY_STOP_MIN_DELTA, EARLY_STOP_PATIENCE, VALIDATION_EVERY_STEPS

logger = logging.getLogger(__name__)


class InvalidMetricError(RuntimeError):
    """The validation metric is NaN or infinite; training stops instead of choosing a 'best' step from garbage."""


class EarlyStopper:
    """Stop after `patience` consecutive checks without an improvement larger than `min_delta`."""

    def __init__(self, patience: int = EARLY_STOP_PATIENCE, min_delta: float = EARLY_STOP_MIN_DELTA) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best_value: Optional[float] = None
        self.best_step: Optional[int] = None
        self.bad_checks = 0

    def update(self, step: int, value: float) -> bool:
        """Record a check. Returns True when this check is a new best."""
        if value is None or not math.isfinite(value):
            raise InvalidMetricError(f"validation metric at step {step} is {value!r}")
        if self.best_value is None or value > self.best_value + self.min_delta:
            self.best_value, self.best_step, self.bad_checks = value, step, 0
            return True
        self.bad_checks += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_checks >= self.patience


class BestWeights:
    """CPU snapshot of all trainable parameters; restore() puts them back and checks names and shapes first."""

    def __init__(self) -> None:
        self.state: Optional[Dict[str, torch.Tensor]] = None
        self.step: Optional[int] = None

    def capture(self, model: torch.nn.Module, step: int) -> None:
        self.state = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.requires_grad}
        self.step = step

    def restore(self, model: torch.nn.Module) -> None:
        if self.state is None:
            raise RuntimeError("no best weights were captured")
        params = dict(model.named_parameters())
        missing = [n for n in self.state if n not in params]
        wrong = [n for n, t in self.state.items() if n in params and params[n].shape != t.shape]
        if missing or wrong:
            raise RuntimeError(f"cannot restore best weights: missing={missing[:3]} shape_mismatch={wrong[:3]}")
        with torch.no_grad():
            for n, t in self.state.items():
                params[n].copy_(t.to(device=params[n].device, dtype=params[n].dtype))


def validation_pr_auc(model, tokenizer, rows: Sequence[dict], max_length: int, batch_size: int) -> float:
    from sklearn.metrics import average_precision_score

    from sentinel.model import predict_logits

    logits = predict_logits(model, tokenizer, [r["prompt"] for r in rows], max_length, batch_size)[:, 0].numpy()
    labels = [r["fraud_label"] for r in rows]
    return float(average_precision_score(labels, logits))


def make_callback(model, tokenizer, val_rows: List[dict], max_length: int, batch_size: int,
                  every: int = VALIDATION_EVERY_STEPS, patience: int = EARLY_STOP_PATIENCE,
                  min_delta: float = EARLY_STOP_MIN_DELTA, metric_fn=None):
    """Build the Trainer callback. `metric_fn(model) -> float` can replace the real scorer (used by tests)."""
    from transformers import TrainerCallback

    metric_fn = metric_fn or (lambda m: validation_pr_auc(m, tokenizer, val_rows, max_length, batch_size))

    class IntervalValidation(TrainerCallback):
        def __init__(self) -> None:
            self.stopper = EarlyStopper(patience, min_delta)
            self.best = BestWeights()
            self.history: List[dict] = []
            self.stopping_step: Optional[int] = None
            self.restored_step: Optional[int] = None
            self._last_checked = -1

        def _check(self, model, step: int) -> None:
            value = metric_fn(model)
            improved = self.stopper.update(step, value)
            if improved:
                self.best.capture(model, step)
            self._last_checked = step
            self.history.append({"step": step, "pr_auc": value, "best": improved})
            logger.info("Validation @ step %d: PR-AUC %.5f%s", step, value, " (best)" if improved else "")
            model.train()                                    # scoring switched the model to eval mode

        def on_step_end(self, args, state, control, model=None, **kw):
            if state.global_step % every == 0:
                self._check(model, state.global_step)
                if self.stopper.should_stop:
                    self.stopping_step = state.global_step
                    control.should_training_stop = True

        def on_train_end(self, args, state, control, model=None, **kw):
            if self._last_checked != state.global_step:      # make sure the final weights are also considered
                self._check(model, state.global_step)
            if self.best.step != state.global_step:
                self.best.restore(model)                     # leave the model on its best weights
            self.restored_step = self.best.step
            logger.info("Restored best weights from step %s", self.restored_step)

        def summary(self) -> dict:
            return {"every_steps": every, "patience": patience, "min_delta": min_delta,
                    "best_step": self.stopper.best_step, "best_pr_auc": self.stopper.best_value,
                    "restored_step": self.restored_step, "stopping_step": self.stopping_step,
                    "stopped_early": self.stopping_step is not None, "history": self.history}

    return IntervalValidation()
