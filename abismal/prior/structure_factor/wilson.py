import math
import torch
from abismal.distributions import FoldedNormal,Nakagami,Rice
from abismal.prior.base import PriorBase
from abismal.prior.wilson import WilsonPriorBase


# Wilson's distributions on structure factor amplitudes are both Nakagami:
#   centric:  Nakagami(m=1/2, Omega=eps*Sigma) = HalfNormal(scale=sqrt(eps*Sigma))
#   acentric: Nakagami(m=1,   Omega=eps*Sigma) = Weibull(2, sqrt(eps*Sigma))

def centric_wilson(epsilon, sigma=1.):
    return Nakagami(0.5, epsilon * sigma)

def acentric_wilson(epsilon, sigma=1.):
    return Nakagami(1.0, epsilon * sigma)

def wilson_distribution(centric, epsilon, sigma=1.):
    """Single Nakagami distribution covering both centric and acentric Wilson priors."""
    omega = torch.as_tensor(epsilon * sigma)
    m = torch.where(centric, 0.5, 1.0).to(omega.dtype)
    return Nakagami(m, omega)


class WilsonPrior(WilsonPriorBase):
    """Wilson's priors on structure factor amplitudes."""

    def _distribution(self, asu_id=None, hkl=None):
        sigma = self.sigma
        if asu_id is None:
            centric = self.rac.centric
            epsilon = self.rac.epsilon
            asu_id = self.rac.asu_id
        else:
            centric = self.rac.gather(self.rac.centric, asu_id, hkl)
            epsilon = self.rac.gather(self.rac.epsilon, asu_id, hkl)
            sigma = self.rac.gather(sigma, asu_id, hkl)
        # Return a real torch Distribution (Nakagami) so that KL against a
        # Nakagami posterior dispatches to the registered analytical form.
        p = wilson_distribution(centric, epsilon, sigma)
        return p

    def flat_distribution(self):
        return self._distribution(asu_id=None, hkl=None)

    def distribution(self, asu_id, hkl):
        return self._distribution(asu_id, hkl)
