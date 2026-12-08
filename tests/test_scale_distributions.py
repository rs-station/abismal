"""Every scale prior, scale posterior and bijector the CLI offers trains: a finite loss with gradients for the scale model."""
import pytest
import torch

from abismal.scaling import ImageScaler
from abismal import tracking
from model_helpers import build_cli_model, synthetic_batch


def _step(*flags):
    torch.manual_seed(0)
    model, _ = build_cli_model(*flags)
    batch = synthetic_batch(model).map(torch.as_tensor)
    model.train()
    with tracking.track() as t:
        model(batch, training=True)
    loss = t.total_loss()
    assert "KL_Σ" in t.metrics
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.scale_model.output_dense.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


REAL_LINE_POSTERIORS = {"normal", "posnormal"}
REAL_LINE_PRIORS = {"normal", "laplace", "cauchy"}


@pytest.mark.parametrize("posterior", sorted(ImageScaler.posterior_dict))
@pytest.mark.parametrize("prior", sorted(ImageScaler.prior_dict))
def test_every_scale_prior_and_posterior_pair_trains_or_is_refused(prior, posterior):
    flags = ("--scale-prior-distribution", prior, "--scale-posterior-distribution", posterior)
    if posterior in REAL_LINE_POSTERIORS and prior not in REAL_LINE_PRIORS:
        with pytest.raises(ValueError, match="negative scales"):
            build_cli_model(*flags)
    else:
        _step(*flags)


@pytest.mark.parametrize("bijector", sorted(ImageScaler.bijector_dict))
def test_every_scale_bijector_trains(bijector):
    _step("--scale-posterior-bijector", bijector)
