import torch
from abismal.prior.base import PriorBase


class WilsonPriorBase(PriorBase):
    """Wilson's priors on structure factor amplitudes."""
    def __init__(self, rac, sigma=1., **kwargs):
        """
        Parameters
        ----------
        rac : ReciprocalASUCollection
        sigma : float or array
            The Σ value for the wilson distribution. The represents the average intensity stratified by a measure
            like resolution. If this is an array it must be length rac.asu_size
        """
        super().__init__(rac)
        # Always a full-length buffer, even for a scalar, so that a saved model
        # restores an empirical Σ through its state_dict.
        sigma = torch.as_tensor(sigma, dtype=torch.float32)
        sigma = sigma * torch.ones(self.rac.asu_size)
        self.register_buffer('_sigma', sigma)

    @property
    def sigma(self):
        return self._sigma
