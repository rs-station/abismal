import numpy as np
import torch
from abismal import tracking


class RunningMoments:
    def __init__(self, axis=-2):
        self.n=0
        self.s=0
        self.mean=0
        self.axis=axis

    def update(self, x, weights=None):
        if weights is None:
            weights = np.ones_like(x)
        self.n += np.sum(weights, axis=self.axis, keepdims=True)
        diff = x - self.mean
        self.mean += np.sum(weights * diff / self.n, axis=self.axis, keepdims=True)
        self.s = self.s + np.sum(weights * diff * (x - self.mean), axis=self.axis, keepdims=True)

    @property
    def var(self):
        if np.sum(self.n) <= 1:
            return None
        return self.s / self.n

    @property
    def std(self):
        return np.sqrt(self.var)
class Standardize(torch.nn.Module):
    """
    Standardize the last axis of its input with running (Welford) moments that
    accumulate while training and are frozen thereafter.

    The moments are buffers: they are saved with the model and moved with it,
    but no optimizer touches them.
    """
    def __init__(self, units, center=True, max_counts=np.inf, epsilon=1e-6):
        super().__init__()
        self.units = units
        self.epsilon = epsilon
        self.center = center
        self.max_counts = max_counts
        self.register_buffer('mean', torch.zeros(units))
        self.register_buffer('m2', torch.zeros(units))
        self.register_buffer('count', torch.zeros(()))
        # A tensor rather than a Python bool so that StandardizationFreezer can
        # flip it mid-training without recompiling a compiled train step.
        self.register_buffer('frozen', torch.zeros((), dtype=torch.bool))

    @property
    def flat_mean(self):
        return self.mean

    @property
    def flat_std(self):
        return self.std

    @property
    def std(self):
        return torch.sqrt(self.var)

    @property
    def var(self):
        # Before any data the moments say nothing, so standardize by mean 0 and
        # variance 1 -- the identity -- rather than divide by count = 0, which made
        # every input exactly zero and an untrained model's output meaningless
        # (NaN after an RMS-normalized layer). Training never sees this: the first
        # forward pass updates the moments before using them.
        return torch.where(
            self.count > 0,
            self.m2.clamp_min(self.epsilon) / self.count,
            torch.ones_like(self.m2),
        )

    @torch.no_grad()
    def update(self, x, rows=None):
        """
        Fold the rows of `x`, shape (n, units), into the running moments: those `rows` (bool, n) selects, if given, so
        that an image the stream has already shown is not counted again.
        """
        x = x.reshape(-1, self.units)
        w = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device) if rows is None else rows.reshape(-1, 1).to(x.dtype)
        k = w.sum()
        # Gate every write on `frozen` instead of branching in Python, which
        # would be read once when a compiled step is traced and never again.
        live = ~self.frozen
        count = torch.where(live, self.count + k, self.count)
        diff = x - self.mean
        new_mean = self.mean + (w * diff).sum(0) / count.clamp_min(1.)
        m2 = self.m2 + (w * diff * (x - new_mean)).sum(0)
        self.count.copy_(count)
        self.mean.copy_(torch.where(live, new_mean, self.mean))
        self.m2.copy_(torch.where(live, m2, self.m2))

    def standardize(self, data):
        if self.center:
            return (data - self.flat_mean) / self.flat_std
        return data / self.flat_std

    def forward(self, data, training=True, rows=None):
        if training:
            self.update(data, rows)
        return self.standardize(data)
def _counted_rows(inputs):
    """The rows to fold into the moments: new to the stream, and not held out of training (context weight 0)."""
    rows = inputs.first_pass
    context = getattr(inputs, 'context_weight', None)
    if context is None:
        return rows
    held_in = context.reshape(-1) > 0
    return held_in if rows is None else rows.reshape(-1).bool() & held_in
class StandardizeMetadata(Standardize):
    def __init__(self, units, max_counts=np.inf, epsilon=1e-6, **kwargs):
        kwargs.pop('center', None)
        super().__init__(units, center=True, max_counts=max_counts, epsilon=epsilon)

    def forward(self, inputs, training=None):
        metadata_out = super().forward(inputs.metadata, training=training, rows=_counted_rows(inputs))
        return inputs._replace(metadata=metadata_out)
class StandardizeIntensities(Standardize):
    def __init__(self, units=1, max_counts=np.inf, epsilon=1e-6, **kwargs):
        kwargs.pop('center', None)
        super().__init__(units, center=False, max_counts=max_counts, epsilon=epsilon)

    def forward(self, inputs, training=None):
        iout = super().forward(inputs.iobs, training=training, rows=_counted_rows(inputs))
        sigout = self.standardize(inputs.sigiobs)
        tracking.add_metric(self.mean.squeeze(), "Imean")
        tracking.add_metric(self.std.squeeze(), "Istd")
        return inputs._replace(iobs=iout, sigiobs=sigout)
