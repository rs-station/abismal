import torch
from abismal import tracking


class ResolutionTrend(torch.nn.Module):
    """
    A learned Wilson falloff T(d) that multiplies the surrogate posterior's intensities on their way to the likelihood
    and the output, while the posterior and its KL stay on a flat scale:

        I_obs ~ s * T(d) * F**2,    F ~ q,    KL[q(F) || flat prior],    log T = log k - b / d**2

    This is the same model as a prior whose Σ follows T(d), with the falloff in two parameters instead of spread over
    every reflection's posterior (a non-centered parameterization), so that it can trade quickly against the scales.
    The parameters are in units of 0.1 of log k and of b, because Adam moves a parameter about the learning rate per
    step.
    """
    def __init__(self, rac):
        super().__init__()
        self.rac = rac
        q = torch.as_tensor(rac.dHKL, dtype=torch.float32).reshape(-1) ** -2
        self.register_buffer('q', q)
        self._log_k = torch.nn.Parameter(torch.tensor(0.))
        self._b = torch.nn.Parameter(torch.tensor(0.))

    def log_trend(self):
        """log T of every reflection in the ASU, by Miller id."""
        return 10. * (self._log_k - self._b * self.q)

    def forward(self, asu_id, hkl):
        """T(d) of the given reflections, shape (reflections, 1)."""
        tracking.add_metric(10. * self._b.detach() * 2., 'TrendB')
        tracking.add_metric(torch.exp(10. * self._log_k.detach()), 'TrendK')
        return torch.exp(self.rac.gather(self.log_trend(), asu_id, hkl)).reshape(-1, 1)
