import math
import torch
from torch import distributions as td
from abismal import tracking
from abismal.likelihood.location_scale import LocationScale


class Ev11Likelihood(LocationScale):
    """
    A normal (or Student-t) likelihood whose variance follows the Evans (2011) error model, learned jointly with the
    rest of the model:

        Var(I_obs) = a·σ² + b²·(s·Î)²

    σ is the integration error and s·Î the predicted intensity averaged over the Monte Carlo samples (s the scale, Î
    the surrogate posterior's intensity), detached by default. a and b are trained on the ELBO with everything else.

    No leave-one-out is needed. The ELBO averages the likelihood over the surrogate posterior, so each observation's
    expected squared residual is (I_obs − s·μ)² + s²·σ_q². The σ_q² term cancels the bias from the observation having
    pulled the posterior toward itself (the EM update for a variance). This holds only if σ_q is calibrated.

    fit='online' estimates a and b outside the ELBO, in closed form, from running sums (online_update). Each training
    batch's observations add to the normal equations of the weighted least-squares fit of their squared residuals,

        y = (I_obs − p)²,  x = (σ², p²),  E[y] = a·σ² + b²·p²,  p the mean prediction over the Monte Carlo samples,

    with weights 1/v̂² at the current estimate v̂ (times the Student t's E-step weight (ν + 1)/(ν + y/v̂) if the
    likelihood is a t), rescaled so that every batch weighs as much as its number of observations. (a, b²) solves the accumulated 2×2 system, with both kept non-negative. The ELBO sees a and b
    as constants. Nothing accumulates for the first `burnin_steps` training steps, while the residuals still reflect an
    unfitted model; a and b hold their starting values until then. The sums restart after 10 and 100 accumulating
    steps, so the remembered fit is weighted at a good estimate. After that they are cumulative (each new batch moves
    the estimate by about 1/t), or decay by 1 − 1/decay_steps per step if decay_steps > 0.

    fit='normal' needs a Student t and splits the likelihood by what it trains: the t trains the model (scales, surrogate
    posterior) with a and b held constant, and a normal likelihood trains a and b with the model held constant. The
    returned value is the t's log probability, so the reported NLL is the t's.

    fit='heldout' trains a and b by gradient descent (with the rest of the model's optimizer) on observations held out
    of training, and on nothing else: the likelihood the model trains on sees a and b as constants, and heldout_loss
    scores the held-out rows under the predictive distribution, the same family with variance v + Var_mc(s·Î) about
    the mean prediction p (both detached), so its gradient reaches a and b only. Nothing trains a and b for the first
    `burnin_steps` steps.

    """
    FORMS = ('ev11', 'photon')

    def __init__(self, a=1., b=0.01, degrees_of_freedom=None, detach=True, fixed=False, fit='elbo', burnin_steps=0,
                 decay_steps=0, fit_b=True, learn_dof=False, form='ev11', c=0.01):
        super().__init__()
        if fit not in ('elbo', 'online', 'normal', 'heldout'):
            raise ValueError(f"fit must be 'elbo', 'online', 'normal' or 'heldout', not {fit!r}")
        if form not in self.FORMS:
            raise ValueError(f"form must be one of {self.FORMS}, not {form!r}")
        if form != 'ev11' and fit == 'online':
            raise ValueError(f"form={form!r} is learned on the ELBO; fit='online' fits only the ev11 form")
        self.form = form
        if fit == 'normal' and degrees_of_freedom is None:
            raise ValueError("fit='normal' splits a Student t from the normal that fits a and b: it needs degrees_of_freedom")
        self.detach = detach
        self.fit = fit
        # fixed: a and b stay at their given values (not trained, so the optimizer never sees them).
        trainable = fit in ('elbo', 'normal', 'heldout') and not fixed
        # fit_b=False: b stays at its starting value whichever way a is fitted.
        self.log_a = torch.nn.Parameter(torch.tensor(math.log(a)), requires_grad=trainable)
        self.log_b = torch.nn.Parameter(torch.tensor(math.log(b)), requires_grad=trainable and fit_b)
        if form == 'photon':
            # The linear term's c >= 0, on a log scale like a and b.
            self.log_c = torch.nn.Parameter(torch.tensor(math.log(c)), requires_grad=trainable)
        self._dof = degrees_of_freedom
        # learn_dof: the Student t's degrees of freedom train on the ELBO with a and b (log scale, starting from
        # degrees_of_freedom), and are held with them by fixed=True.
        self.learn_dof = learn_dof
        if learn_dof:
            if degrees_of_freedom is None or fit != 'elbo':
                raise ValueError("learn_dof needs a Student t (degrees_of_freedom) and fit='elbo'")
            self.log_nu = torch.nn.Parameter(torch.tensor(math.log(degrees_of_freedom)), requires_grad=trainable)
        if fit == 'online':
            self.burnin_steps = int(burnin_steps)
            self.fit_b = fit_b
            self.decay = 1. - 1. / decay_steps if decay_steps > 0 else 1.
            # The estimate (a, b²), the normal equations' running sums and the training step count.
            self.register_buffer('theta', torch.tensor([a, b * b], dtype=torch.float64))
            self.register_buffer('xx', torch.zeros(2, 2, dtype=torch.float64))
            self.register_buffer('xy', torch.zeros(2, dtype=torch.float64))
            self.register_buffer('steps', torch.zeros((), dtype=torch.int64))
        if fit == 'heldout':
            self.burnin_steps = int(burnin_steps)
            self.register_buffer('steps', torch.zeros((), dtype=torch.int64))

    @property
    def degrees_of_freedom(self):
        if self.learn_dof:
            return torch.exp(self.log_nu)
        return self._dof

    @property
    def a(self):
        if self.fit == 'online':
            return self.theta[0].float()
        return torch.exp(self.log_a)

    @property
    def b(self):
        if self.fit == 'online':
            return torch.sqrt(self.theta[1]).float()
        return torch.exp(self.log_b)

    @torch.compiler.disable
    @torch.no_grad()
    def online_update(self, ipred, iobs, sigiobs, valid, subtract_spread=False):
        """
        fit='online': add one training batch to the running sums and re-solve for (a, b²). `valid` marks the
        observations that count (shape like iobs or (reflections,)). Runs eagerly: compiled, it pinned the batch size
        and recompiled the training step for every batch.

        subtract_spread: take the Monte Carlo variance of the prediction off each squared residual. For observations
        held out of training, whose residual is the noise plus the posterior's predictive spread; the likelihood
        already accounts for that spread by averaging over the samples.
        """
        self.steps += 1
        active = (self.steps > self.burnin_steps).to(torch.float64)
        p = ipred.mean(-1).reshape(-1).double()
        residual2 = torch.square(iobs.reshape(-1).double() - p)
        y = residual2
        if subtract_spread:
            y = y - ipred.double().var(-1, correction=1).reshape(-1)
        x = torch.stack([torch.square(sigiobs.reshape(-1).double()), torch.square(p)], -1)
        # Rows that don't count are zeroed, not just given zero weight: an excluded row can hold a non-finite
        # prediction, and 0·nan would poison the running sums for good.
        ok = valid.reshape(-1).bool() & torch.isfinite(y) & torch.isfinite(x).all(-1)
        y = torch.where(ok, y, 0.)
        residual2 = torch.where(ok, residual2, 0.)
        x = torch.where(ok[:, None], x, 0.)
        v = (x * self.theta).sum(-1).clamp_min(1e-30)
        w = ok.to(torch.float64) / torch.square(v)
        if self.degrees_of_freedom is not None:
            nu = float(self.degrees_of_freedom)  # a tensor if learned; the online fit doesn't learn it
            # The E-step weight from the raw residual: net of the spread it can be negative.
            w = w * (nu + 1.) / (nu + residual2 / v)
        # Each batch counts in proportion to its valid observations, whatever the scale of v̂: otherwise the first
        # batches, weighted at the starting a and b, can outweigh everything after them by orders of magnitude.
        n = ok.to(torch.float64).sum()
        w = w * n / w.sum().clamp_min(1e-300) * active
        # Hold the (empty) sums during the burn-in. After 10 and after 100 accumulating steps, start them over: the
        # first batches are weighted at a poor v̂, and their leverage on b would otherwise outlast every later batch
        # (iteratively reweighted least squares, done twice).
        k = self.steps - self.burnin_steps
        restart = ((k == 11) | (k == 101)).to(torch.float64)
        keep = (self.decay * active + (1. - active)) * (1. - restart)
        self.xx.copy_(keep * self.xx + torch.einsum('n,ni,nj->ij', w, x, x))
        self.xy.copy_(keep * self.xy + torch.einsum('n,ni,n->i', w, x, y))
        # Solve the 2×2 system; if either coefficient comes out negative, fit the other alone with it at zero.
        (s11, s12), (_, s22) = self.xx
        y1, y2 = self.xy
        det = s11 * s22 - s12 * s12
        a = (s22 * y1 - s12 * y2) / det
        b2 = (s11 * y2 - s12 * y1) / det
        a_only = (y1 / s11).clamp_min(0.)
        b2_only = (y2 / s22).clamp_min(0.)
        both = (a > 0) & (b2 >= 0) & (det > 0)
        theta = torch.where(both, torch.stack([a, b2]),
                torch.where(a > 0, torch.stack([a_only, torch.zeros_like(a)]), torch.stack([torch.zeros_like(a), b2_only])))
        if not self.fit_b:
            # b held at its starting value: a alone fits what the b term leaves, a = Σw·σ²·(y − b²p²) / Σw·σ⁴.
            b2 = self.theta[1]
            theta = torch.stack([((y1 - b2 * s12) / s11).clamp_min(0.), b2])
        # Keep the starting values until the sums hold data.
        ready = (s11 > 0) & torch.isfinite(theta).all() & (theta[0] > 0)
        self.theta.copy_(torch.where(ready, theta, self.theta))

    @property
    def c(self):
        return torch.exp(self.log_c)

    def variance(self, ipred, sigiobs, detach_parameters=False):
        # ipred is (reflections, mc samples) and sigiobs is (reflections, 1). The intensity terms use the sample
        # mean p of s·I. Detached (the default), the scales and posterior cannot move it to change their own variance.
        imean = (ipred.detach() if self.detach else ipred).mean(-1, keepdim=True)
        a, b = self.a, self.b
        if detach_parameters:
            a, b = a.detach(), b.detach()
        var = a * torch.square(sigiobs) + torch.square(b * imean)
        if self.form == 'photon':
            # A counting term linear in the predicted intensity.
            c = self.c.detach() if detach_parameters else self.c
            var = var + c * imean.clamp_min(0.)
        return var

    def _sample_variance(self, mu, sigiobs):
        """The noise variance a·σ² + b²·μ² (+ c·μ for the photon form) at each sample μ, not at their mean."""
        var = self.a * torch.square(sigiobs) + torch.square(self.b * mu)
        if self.form == 'photon':
            var = var + self.c * mu.clamp_min(0.)
        return var

    def forward(self, ipred, iobs, sigiobs):
        if self.fit == 'normal':
            # Only a and b see the normal term's gradient; subtracting its value leaves the t's as the log probability.
            sd = torch.sqrt(self.variance(ipred.detach(), sigiobs))
            model = td.StudentT(self.degrees_of_freedom, iobs, sd.detach()).log_prob(ipred)
            error_model = td.Normal(iobs, sd).log_prob(ipred.detach())
            return model + error_model - error_model.detach()
        # fit='heldout': the model trains with a and b as constants; only heldout_loss trains them.
        sd = torch.sqrt(self.variance(ipred, sigiobs, detach_parameters=self.fit == 'heldout'))
        return self._distribution(iobs, sd).log_prob(ipred)

    def _distribution(self, loc, sd):
        if self.degrees_of_freedom is None:
            return td.Normal(loc, sd)
        return td.StudentT(self.degrees_of_freedom, loc, sd)

    def heldout_loss(self, ipred, iobs, sigiobs, valid):
        """
        fit='heldout': the negative log predictive probability of the `valid` observations, which trained nothing,
        averaged over them, as a function of a and b alone. The prediction is the Monte Carlo mean p with variance
        v(a, b) + Var_mc(s·Î): the noise plus the posterior's predictive spread. Zero (with a zero gradient) during
        the burn-in or with no valid rows. Each row's spread is estimated from the Monte Carlo samples, and that noise
        biases a upward (about 10% at 32 samples on synthetic data); the online fit, linear in the spread, is unbiased.
        """
        self.steps += 1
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
        tracking.add_metric(torch.where(ok, share, 0.).sum().detach() / ok.sum().clamp_min(1), 'Ev11spreadShare')
        active = (self.steps > self.burnin_steps).to(nll.dtype)
        loss = active * nll.sum() / ok.sum().clamp_min(1)
        tracking.add_metric(nll.sum().detach() / ok.sum().clamp_min(1), 'Ev11heldoutNLL')
        return loss

    @torch.no_grad()
    def register_metrics(self, ipred, iobs, sigiobs, weight=None):
        super().register_metrics(ipred, iobs, sigiobs, weight=weight)
        tracking.add_metric(self.a, 'Ev11a')
        tracking.add_metric(self.b, 'Ev11b')
        if self.form == 'photon':
            tracking.add_metric(self.c, 'Ev11c')
        if self.learn_dof:
            tracking.add_metric(self.degrees_of_freedom.detach(), 'Ev11nu')
