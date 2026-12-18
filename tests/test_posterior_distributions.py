"""Every structure factor and intensity posterior the CLI offers gives a finite loss and KL against the Wilson prior."""
import pytest
import torch

from abismal import tracking
from model_helpers import build_cli_model, synthetic_batch

SUPPORTED = {
    "structure_factor": ["foldednormal", "rice", "nakagami", "lognormal"],
    "intensity": ["foldednormal", "gamma", "lognormal"],
}
UNSUPPORTED = [("structure_factor", "gamma"), ("intensity", "rice"), ("intensity", "nakagami")]


@pytest.mark.parametrize(("kind", "distribution"), [(k, d) for k, ds in SUPPORTED.items() for d in ds])
def test_the_loss_and_kl_are_finite(kind, distribution):
    torch.manual_seed(0)
    model, _ = build_cli_model("--posterior-type", kind, "--posterior-distribution", distribution)
    batch = synthetic_batch(model).map(torch.as_tensor)
    model.train()
    with tracking.track() as t:
        model(batch, training=True)
    assert torch.isfinite(t.metrics["KL"])
    loss = t.total_loss()
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.surrogate_posterior.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize(("kind", "distribution"), UNSUPPORTED)
def test_unsupported_pairs_are_refused(kind, distribution):
    with pytest.raises(ValueError, match="not supported"):
        build_cli_model("--posterior-type", kind, "--posterior-distribution", distribution)
