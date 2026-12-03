import torch
from torch import distributions as td
from abismal.surrogate_posterior.surrogate_posterior import PositiveParameter


class NormalPosteriorBase(object):
    """
    A base class for creating normal posteriors. 
    """
    def __init__(self, rac, loc_init=None, scale_init=None, epsilon=1e-12, **kwargs):
        super().__init__(rac, epsilon=epsilon, **kwargs)

        if loc_init is None:
            loc_init = torch.ones(rac.asu_size)
        if scale_init is None:
            scale_init = 0.01 * torch.ones(rac.asu_size)

        self.loc = PositiveParameter(loc_init)
        self.scale = PositiveParameter(scale_init, shift=epsilon)

    def _distribution(self, loc, scale):
        q = td.Normal(
            loc, 
            scale, 
        )
        return q

    def distribution(self, asu_id, hkl):
        loc = self.loc.gather(self.rac, asu_id, hkl)
        scale = self.scale.gather(self.rac, asu_id, hkl)
        q = self._distribution(loc, scale)
        return q

    def flat_distribution(self):
        q = self._distribution(self.loc(), self.scale())
        return q
