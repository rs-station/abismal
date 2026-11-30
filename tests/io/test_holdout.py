"""Holding out a fraction of every image's reflections for validation."""
import numpy as np
import pytest
import torch

from abismal.io.pipeline import ImageCache, BatchStream, holdout_mask
from abismal import tracking
from model_helpers import build_small_model, synthetic_batch


def _images(n=12, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(10, 60))
        out.append((
            np.zeros((k, 1), np.int32), rng.integers(-20, 20, (k, 3)).astype(np.int32),
            np.ones((k, 1), np.float32), np.ones((k, 1), np.float32),
            rng.normal(size=(k, 2)).astype(np.float32),
            rng.normal(size=(k, 1)).astype(np.float32), np.ones((k, 1), np.float32),
        ))
    return out


def test_mask_is_stable_and_about_the_right_size():
    images = _images(50)
    masks = [holdout_mask(im, 0.2) for im in images]
    again = [holdout_mask(im, 0.2) for im in images]
    assert all((a == b).all() for a, b in zip(masks, again))
    frac = np.concatenate(masks).mean()
    assert 0.15 < frac < 0.25
    # every image keeps a training reflection, even when almost all are held out
    assert all((~holdout_mask(im, 0.999)).any() for im in images)


def test_train_and_validate_partition_the_reflections():
    images = _images()
    cache = ImageCache(images)
    train = list(BatchStream(cache, batch_size=100, holdout_fraction=0.3, holdout_role='train'))
    val = list(BatchStream(cache, batch_size=100, holdout_fraction=0.3, holdout_role='validate'))
    total = sum(len(im[0]) for im in images)
    n_train = sum(len(b.iobs) for b in train)
    held = sum(int(b.loss_weight.sum()) for b in val)
    assert sum(len(b.iobs) for b in val) == total
    assert n_train + held == total
    assert all(((b.loss_weight + b.context_weight) == 1).all() for b in val)
    assert train[0].loss_weight is None and train[0].context_weight is None


def test_held_out_intensities_do_not_reach_the_training_reflections():
    """Changing a held-out intensity must not change any training reflection's scale."""
    torch.manual_seed(0)
    model = build_small_model(standardize=False)
    model.scale_model.metadata_noise_factor = 0.
    model.eval()
    batch = synthetic_batch(model).map(torch.as_tensor)
    holdout = torch.zeros(len(batch.iobs), dtype=torch.bool)
    holdout[::4] = True
    batch = batch._replace(context_weight=(~holdout).float(), loss_weight=holdout.float())

    def scale_params(b):
        torch.manual_seed(0)
        return model.scale_model(b, mc_samples=2, training=False)

    a = scale_params(batch)
    iobs = batch.iobs.clone()
    iobs[holdout] *= 100.
    b = scale_params(batch._replace(iobs=iobs, sigiobs=batch.sigiobs))
    assert torch.allclose(a[~holdout], b[~holdout])


def test_validation_metrics_come_from_held_out_rows():
    torch.manual_seed(0)
    model = build_small_model()
    batch = synthetic_batch(model).map(torch.as_tensor)
    with torch.no_grad(), tracking.track():
        model(batch, training=True)  # the standardization layers need moments
    model.eval()
    holdout = torch.zeros(len(batch.iobs), dtype=torch.bool)
    holdout[::5] = True
    with torch.no_grad(), tracking.track() as t:
        model(batch._replace(context_weight=(~holdout).float(), loss_weight=holdout.float()), training=False)
    assert torch.isfinite(t.total_loss())
    assert {'NLL', 'KL', 'CCpred'} <= set(t.metrics)


def test_loss_counts_only_weighted_rows():
    """With loss weight on a subset of rows, the objective is that subset's alone."""
    torch.manual_seed(0)
    model = build_small_model()
    batch = synthetic_batch(model).map(torch.as_tensor)
    with torch.no_grad(), tracking.track():
        model(batch, training=True)  # standardization moments
    model.eval()
    keep = torch.zeros(len(batch.iobs), dtype=torch.bool)
    keep[batch.image_id == 1] = True

    def nll(b):
        torch.manual_seed(0)
        with torch.no_grad(), tracking.track() as t:
            model(b, training=False)
        return float(t.metrics["NLL"])

    weighted = nll(batch._replace(loss_weight=keep.float()))
    # Image 1 alone, scored with the same context: drop the other images' loss only
    assert weighted != nll(batch)
    # Changing an unweighted row's intensity cannot change the weighted loss
    # unless it feeds the shared context -- give it no context either.
    iobs = batch.iobs.clone()
    iobs[~keep] *= 3.
    a = nll(batch._replace(loss_weight=keep.float(), context_weight=keep.float()))
    b = nll(batch._replace(iobs=iobs, loss_weight=keep.float(), context_weight=keep.float()))
    assert a == pytest.approx(b, rel=1e-5)


def test_held_out_training_counts_each_image_once():
    """Dropping rows makes new arrays every pass; an image must still count as new on its first pass only."""
    cache = ImageCache(_images())
    stream = BatchStream(cache, batch_size=5, holdout_fraction=0.3, holdout_role='train')
    first = [b.first_pass for b in stream.iterate(prefetch=0)]
    second = [b.first_pass for b in stream.iterate(prefetch=0)]
    assert all(f.all() for f in first)
    assert not any(f.any() for f in second)


def test_calibrate_batches_carry_the_held_out_rows_without_weight():
    images = _images()
    cache = ImageCache(images)
    cal = list(BatchStream(cache, batch_size=100, holdout_fraction=0.3, holdout_role='calibrate'))
    val = list(BatchStream(cache, batch_size=100, holdout_fraction=0.3, holdout_role='validate'))
    assert sum(len(b.iobs) for b in cal) == sum(len(im[0]) for im in images)
    for c, v in zip(cal, val):
        assert (c.context_weight == v.context_weight).all()
        assert (c.loss_weight == c.context_weight).all()


def _calibrating_model():
    from abismal.likelihood import Ev11Likelihood
    torch.manual_seed(0)
    model = build_small_model()
    model.likelihood = Ev11Likelihood(a=1., b=0.01, fit='online')
    batch = synthetic_batch(model).map(torch.as_tensor)
    held = torch.zeros(len(batch.iobs), dtype=torch.bool)
    held[::4] = True
    keep = (~held).float()
    return model, batch._replace(context_weight=keep, loss_weight=keep), held


def test_held_out_rows_fit_the_error_model_and_train_nothing_else():
    model, batch, held = _calibrating_model()
    state = {k: v.clone() for k, v in model.state_dict().items()}

    def step(b):
        model.load_state_dict(state)
        torch.manual_seed(1)
        with tracking.track() as t:
            model(b, training=True)
            loss = t.total_loss()
        grads = torch.autograd.grad(loss, [p for p in model.parameters() if p.requires_grad], allow_unused=True)
        return float(loss.detach()), grads, model.likelihood.theta.clone(), model.surrogate_posterior.seen.clone()

    loss_a, grads_a, theta_a, seen_a = step(batch)
    iobs = batch.iobs.clone()
    iobs[held] *= 10.
    loss_b, grads_b, theta_b, seen_b = step(batch._replace(iobs=iobs))
    # the held-out intensities move a and b ...
    assert not torch.allclose(theta_a, theta_b)
    # ... and nothing else: the objective, its gradients and the reflections marked seen are unchanged
    assert loss_a == pytest.approx(loss_b, rel=1e-5)
    for ga, gb in zip(grads_a, grads_b):
        if ga is not None:
            assert torch.allclose(ga, gb, rtol=1e-4, atol=1e-6)
    assert (seen_a == seen_b).all()


def test_held_out_rows_are_not_marked_seen_or_counted():
    model, batch, held = _calibrating_model()
    model.kl_reflection_weights = 'exact'
    model.kl_counts = torch.zeros(model.surrogate_posterior.rac.asu_size)
    with torch.no_grad(), tracking.track():
        model(batch, training=True)
    rac = model.surrogate_posterior.rac
    ids = rac._miller_ids(batch.asu_id, batch.hkl).reshape(-1)
    only_held = set(ids[held].tolist()) - set(ids[~held].tolist()) - {-1}
    kept = set(ids[~held].tolist()) - {-1}
    assert only_held and kept
    assert not model.surrogate_posterior.seen[list(only_held)].any()
    assert model.surrogate_posterior.seen[list(kept)].all()
    assert (model.kl_counts[list(only_held)] == 0).all()


def test_spread_subtraction():
    from abismal.likelihood import Ev11Likelihood
    torch.manual_seed(0)
    n, mc = 20000, 64
    sig = torch.ones(n, 1)
    truth = torch.full((n, 1), 10.)
    iobs = truth + 2. * torch.randn(n, 1)                 # noise variance 4 = a·σ² with a = 4
    # A calibrated posterior: its centre is off the truth by about its own spread (variance 9)
    ipred = truth + 3. * torch.randn(n, 1) + 3. * torch.randn(n, mc)
    valid = torch.ones(n, 1, dtype=torch.bool)
    lik = Ev11Likelihood(a=1., b=1e-4, fit='online', fit_b=False)
    for _ in range(3):
        lik.online_update(ipred, iobs, sig, valid, subtract_spread=True)
    assert float(lik.a) == pytest.approx(4., rel=0.1)
    lik = Ev11Likelihood(a=1., b=1e-4, fit='online', fit_b=False)
    for _ in range(3):
        lik.online_update(ipred, iobs, sig, valid)
    assert float(lik.a) > 8.


def test_online_fit_ignores_non_finite_excluded_rows():
    from abismal.likelihood import Ev11Likelihood
    torch.manual_seed(0)
    n = 1000
    sig = torch.ones(n, 1)
    iobs = 10. + 3. * torch.randn(n, 1)
    ipred = torch.full((n, 8), 10.)
    valid = torch.ones(n, 1, dtype=torch.bool)
    ipred[:10] = float('nan')
    valid[:10] = False
    lik = Ev11Likelihood(a=1., b=1e-4, fit='online', fit_b=False)
    lik.online_update(ipred, iobs, sig, valid, subtract_spread=True)
    assert torch.isfinite(lik.xx).all() and torch.isfinite(lik.xy).all()
    assert float(lik.a) == pytest.approx(9., rel=0.15)


def _heldout_model():
    from abismal.likelihood import Ev11Likelihood
    model, batch, held = _calibrating_model()
    model.likelihood = Ev11Likelihood(a=1., b=0.01, degrees_of_freedom=32., fit='heldout')
    return model, batch, held


def _grads(model, b):
    torch.manual_seed(1)
    with tracking.track() as t:
        model(b, training=True)
        loss = t.total_loss()
    params = [p for p in model.parameters() if p.requires_grad]
    return dict(zip([id(p) for p in params], torch.autograd.grad(loss, params, allow_unused=True)))


def test_heldout_fit_trains_a_and_b_on_the_held_out_rows_only():
    model, batch, held = _heldout_model()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    lik = {id(model.likelihood.log_a), id(model.likelihood.log_b)}

    def run(b):
        model.load_state_dict(state)
        return _grads(model, b)

    ga = run(batch)
    iobs = batch.iobs.clone()
    iobs[held] *= 10.
    gb = run(batch._replace(iobs=iobs))
    for k in ga:
        if ga[k] is None:
            continue
        if k in lik:
            # the held-out intensities are all that trains a and b ...
            assert not torch.allclose(ga[k], gb[k])
        else:
            # ... and they reach nothing else
            assert torch.allclose(ga[k], gb[k], rtol=1e-4, atol=1e-6)
    # Without the held-out rows' loss, a and b get no gradient: the model's own likelihood holds them constant.
    model.load_state_dict(state)
    none = _grads(model, batch._replace(context_weight=None, loss_weight=None))
    assert all(none[k] is None or (none[k] == 0).all() for k in lik)


def test_heldout_fit_recovers_the_noise_net_of_the_spread():
    from abismal.likelihood import Ev11Likelihood
    torch.manual_seed(0)
    # Many samples: with few, the noise in each row's spread biases the maximum-likelihood a upward (about +10% at
    # the default 32).
    n, mc = 20000, 512
    sig = torch.ones(n, 1)
    truth = torch.full((n, 1), 10.)
    iobs = truth + 2. * torch.randn(n, 1)                 # noise variance 4 = a·σ²
    ipred = truth + 3. * torch.randn(n, 1) + 3. * torch.randn(n, mc)
    valid = torch.ones(n, 1, dtype=torch.bool)
    lik = Ev11Likelihood(a=1., b=1e-4, fit='heldout', fit_b=False)
    opt = torch.optim.Adam([lik.log_a], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        lik.heldout_loss(ipred, iobs, sig, valid).backward()
        opt.step()
    assert float(lik.a) == pytest.approx(4., rel=0.1)


def test_heldout_fit_waits_out_the_burn_in():
    from abismal.likelihood import Ev11Likelihood
    lik = Ev11Likelihood(a=1., b=0.1, fit='heldout', burnin_steps=2)
    ipred, iobs, sig = torch.randn(50, 4) + 5., torch.randn(50, 1) + 5., torch.ones(50, 1)
    valid = torch.ones(50, 1, dtype=torch.bool)
    for expect_zero in (True, True, False):
        lik.zero_grad()
        lik.heldout_loss(ipred, iobs, sig, valid).backward()
        assert (lik.log_a.grad == 0).item() is expect_zero
