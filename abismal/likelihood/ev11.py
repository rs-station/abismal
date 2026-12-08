import math
import torch
from torch import distributions as td
from abismal import tracking
from abismal.likelihood.location_scale import LocationScale


class Ev11Likelihood(LocationScale):
    """
    A normal (or Student-t) likelihood whose variance follows the Evans (2011) error model:

        Var(I_obs) = a·σ² + b²·(s·Î)²

    σ is the integration error and s·Î the predicted intensity averaged over the Monte Carlo samples (s the scale, Î
    the surrogate posterior's intensity), detached, so the scales and the posterior cannot move their own variance.

    a and b are trained by gradient descent (with the rest of the model's optimizer) on observations held out of
    training, and on nothing else: the likelihood the model trains on sees a and b as constants, and heldout_loss
    scores the held-out rows under the predictive distribution, the same family with variance v + Var_mc(s·Î) about
    the mean prediction p (both detached), so its gradient reaches a and b only. fixed=True holds them at their
    starting values instead.
    """
    def __init__(self, a=1., b=0.01, degrees_of_freedom=None, fixed=False):
        super().__init__()
        self.fixed = fixed
        self.log_a = torch.nn.Parameter(torch.tensor(math.log(a)), requires_grad=not fixed)
        self.log_b = torch.nn.Parameter(torch.tensor(math.log(b)), requires_grad=not fixed)
        self.degrees_of_freedom = degrees_of_freedom

    @property
    def a(self):
        return torch.exp(self.log_a)

    @property
    def b(self):
        return torch.exp(self.log_b)

    def variance(self, ipred, sigiobs, detach_parameters=False):
        # ipred is (reflections, mc samples) and sigiobs is (reflections, 1). The intensity term uses the sample
        # mean p of s·I, detached.
        imean = ipred.detach().mean(-1, keepdim=True)
        a, b = self.a, self.b
        if detach_parameters:
            a, b = a.detach(), b.detach()
        return a * torch.square(sigiobs) + torch.square(b * imean)

    def _sample_variance(self, mu, sigiobs):
        """The noise variance a·σ² + b²·μ² at each sample μ, not at their mean (abismal.check_calibration's mixture)."""
        return self.a * torch.square(sigiobs) + torch.square(self.b * mu)

    def forward(self, ipred, iobs, sigiobs):
        # The model trains with a and b as constants; only heldout_loss trains them.
        sd = torch.sqrt(self.variance(ipred, sigiobs, detach_parameters=True))
        return self._distribution(iobs, sd).log_prob(ipred)

    def _distribution(self, loc, sd):
        if self.degrees_of_freedom is None:
            return td.Normal(loc, sd)
        return td.StudentT(self.degrees_of_freedom, loc, sd)

    def heldout_loss(self, ipred, iobs, sigiobs, valid):
        """
        The negative log predictive probability of the `valid` observations, which trained nothing, averaged over
        them, as a function of a and b alone. The prediction is the Monte Carlo mean p with variance
        v(a, b) + Var_mc(s·Î): the noise plus the posterior's predictive spread. Zero (with a zero gradient) with no
        valid rows. Each row's spread is estimated from the Monte Carlo samples, and that noise biases a upward
        (about 10% at 32 samples on synthetic data).
        """
        ipred = ipred.detach()
        p = ipred.mean(-1, keepdim=True)
        spread = ipred.var(-1, correction=1, keepdim=True)
        ok = valid.reshape(iobs.shape).bool() & torch.isfinite(p) & torch.isfinite(spread)
        p, spread = torch.where(ok, p, iobs), torch.where(ok, spread, 1.)
        samples = torch.where(ok, ipred, iobs)
        noise = self.variance(samples, sigiobs)
        nll = -self._distribution(p, torch.sqrt(noise + spread)).log_prob(iobs)
        nll = torch.where(ok, nll, 0.)
        # The share of the predictive variance that is the posterior's spread rather than noise.
        share = spread.detach() / (noise.detach() + spread)
        n = ok.sum().clamp_min(1)
        tracking.add_metric(torch.where(ok, share, 0.).sum().detach() / n, 'Ev11spreadShare')
        tracking.add_metric(nll.sum().detach() / n, 'Ev11heldoutNLL')
        return nll.sum() / n

    @torch.no_grad()
    def register_metrics(self, ipred, iobs, sigiobs, weight=None):
        super().register_metrics(ipred, iobs, sigiobs, weight=weight)
        tracking.add_metric(self.a, 'Ev11a')
        tracking.add_metric(self.b, 'Ev11b')
