"""--online-merge: the conventional merge and half-data CC½ kept during training."""
import numpy as np
import pytest
import torch
from abismal import tracking
from abismal.merging.online_merge import OnlineMerge, image_halves
from model_helpers import build_small_model, synthetic_batch, build_cli_model


def _rac():
    return build_small_model().surrogate_posterior.rac


def _images(rac, num_images, refls, rng, J, scales, noise=0., asu_rows=None):
    """Observations I = s_i J_h (+ noise) of random reflections, as the arguments update() takes."""
    n = rac.asu_size if asu_rows is None else asu_rows
    rows = [rng.choice(n, refls, replace=False) for _ in range(num_images)]
    ids = np.concatenate(rows)
    image_id = np.repeat(np.arange(num_images), refls)
    H = rac.Hunique[torch.as_tensor(ids)]
    s = np.asarray(scales)[image_id]
    I = s * J[ids] + noise * rng.normal(size=len(ids))
    return dict(
        asu_id=torch.zeros(len(ids), 1, dtype=torch.int64), hkl=H, hkl_in=H,
        valid=torch.ones(len(ids), 1, dtype=torch.bool),
        scale=torch.as_tensor(s)[:, None].expand(-1, 4), iobs=torch.as_tensor(I)[:, None],
        variance=torch.ones(len(ids), 1, dtype=torch.float64), image_id=torch.as_tensor(image_id),
        num_images=num_images,
    )


def test_halves_depend_only_on_the_image_not_its_row_order_or_batch():
    rng = np.random.default_rng(0)
    hkl = torch.as_tensor(rng.integers(-20, 20, (50, 3)))
    image_id = torch.as_tensor(np.repeat(np.arange(5), 10))
    a = image_halves(hkl, image_id, 5)
    perm = torch.as_tensor(np.concatenate([rng.permutation(10) + 10 * i for i in range(5)]))
    assert torch.equal(image_halves(hkl[perm], image_id, 5), a)
    # The same image alone in a batch gets the same half.
    assert image_halves(hkl[20:30], torch.zeros(10, dtype=torch.int64), 1)[0] == a[2]
    many = image_halves(torch.as_tensor(rng.integers(-20, 20, (4000, 3))), torch.as_tensor(np.repeat(np.arange(400), 10)), 400)
    assert 150 < int(many.sum()) < 250


def test_noise_free_observations_merge_to_the_truth_with_any_scales():
    rac = _rac()
    rng = np.random.default_rng(1)
    J = rng.gamma(1., 5., rac.asu_size)
    om = OnlineMerge(rac, steps_per_epoch=3)
    for _ in range(6):
        om.update(**_images(rac, 20, 30, rng, J, rng.lognormal(0., .5, 20)))
    I, SIGI = om.merged()
    seen = np.isfinite(I)
    assert seen.sum() > 100
    np.testing.assert_allclose(I[seen], J[seen], rtol=1e-9)
    assert np.all(SIGI[seen] > 0)


def test_the_variance_counts_each_image_once_however_often_it_is_revisited():
    rac = _rac()
    rng = np.random.default_rng(2)
    J = np.ones(rac.asu_size)
    batch = _images(rac, 10, 30, rng, J, np.ones(10))
    first = dict(batch, first_pass=torch.ones(len(batch['iobs']), dtype=torch.bool))
    again = dict(batch, first_pass=torch.zeros(len(batch['iobs']), dtype=torch.bool))
    once = OnlineMerge(rac, steps_per_epoch=1000)
    once.update(**first)
    many = OnlineMerge(rac, steps_per_epoch=1000)
    many.update(**first)
    for _ in range(9):
        many.update(**again)
    np.testing.assert_allclose(many.merged()[1], once.merged()[1], rtol=0.02, equal_nan=True)


def test_old_scales_decay_over_about_one_window():
    rac = _rac()
    rng = np.random.default_rng(3)
    J = np.ones(rac.asu_size)
    om = OnlineMerge(rac, steps_per_epoch=5)
    batch = _images(rac, 10, 30, rng, J, np.ones(10))
    seen = torch.zeros(len(batch['iobs']), dtype=torch.bool)
    om.update(**dict(batch, first_pass=~seen))
    for _ in range(4):
        om.update(**dict(batch, first_pass=seen))     # the old scale: I/s = 1
    for _ in range(50):
        om.update(**dict(batch, iobs=2. * batch['iobs'], first_pass=seen))   # the data now say 2, for 10 windows
    I, _ = om.merged()
    assert np.nanmax(np.abs(I - 2.)) < 1e-3


def test_cchalf_is_one_without_noise_and_near_zero_for_noise_alone():
    rac = _rac()
    rng = np.random.default_rng(4)
    J = rng.gamma(1., 5., rac.asu_size)
    clean = OnlineMerge(rac, steps_per_epoch=1000, nbins=4)
    noise = OnlineMerge(rac, steps_per_epoch=1000, nbins=4)
    for _ in range(20):
        b = _images(rac, 30, 60, rng, J, np.ones(30))
        clean.update(**b)
        noise.update(**dict(b, iobs=torch.as_tensor(rng.normal(size=b['iobs'].shape))))
    t = clean.shells(0)
    np.testing.assert_allclose(t['cchalf'], 1., atol=1e-9)
    np.testing.assert_allclose(t['w'], 1., atol=1e-9)
    t = noise.shells(0)
    assert np.all(np.abs(t['cchalf']) < 0.15)
    assert np.all(t['w'] < 0.25)
    assert np.all(t['n'] > 50)


def test_a_model_with_online_merge_writes_its_columns():
    model, args = build_cli_model()
    batch = synthetic_batch(model, num_images=6, refls_per_image=40).map(torch.as_tensor)
    model.train()
    for _ in range(3):
        with tracking.track():
            model(batch, training=True)
    out = next(model.surrogate_posterior.to_datasets(seen=True))
    for k in ('IML', 'SIGIML'):
        assert k in out.columns
    assert np.isfinite(out['IML'].to_numpy(float)).any()
    # Evaluation passes add nothing.
    before = model.surrogate_posterior.online_merge.s0.clone()
    with tracking.track(), torch.no_grad():
        model(batch, training=False)
    assert torch.equal(model.surrogate_posterior.online_merge.s0, before)


def test_without_the_online_merge_nothing_changes():
    model, _ = build_cli_model("--no-online-merge")
    assert model.surrogate_posterior.online_merge is None
    batch = synthetic_batch(model).map(torch.as_tensor)
    with tracking.track():
        model(batch, training=True)
    out = next(model.surrogate_posterior.to_datasets(seen=True))
    assert not any(c.startswith('IML') for c in out.columns)


def test_anomalous_output_and_ccanom():
    model = build_small_model()
    rac = model.surrogate_posterior.rac
    model.surrogate_posterior.online_merge = OnlineMerge(rac, steps_per_epoch=10, nbins=2)
    rng = np.random.default_rng(5)
    J = rng.gamma(1., 5., rac.asu_size)
    om = model.surrogate_posterior.online_merge
    for _ in range(30):
        om.update(**_images(rac, 40, 80, rng, J, np.ones(40)))
    t = om.shells(0)
    # Noise-free: anomalous differences agree between the halves wherever both mates were seen in both.
    assert np.all(t['n_anom'] > 10)
    np.testing.assert_allclose(t['ccanomhalf'], 1., atol=1e-9)
    out = next(model.surrogate_posterior.to_datasets(seen=False))
    for k in ('IML(+)', 'IML(-)', 'SIGIML(+)'):
        assert k in out.columns


def test_rows_held_out_of_training_stay_out_of_the_merge():
    model, _ = build_cli_model()
    batch = synthetic_batch(model, num_images=6, refls_per_image=40).map(torch.as_tensor)
    n = len(batch.iobs)
    held = torch.zeros(n)
    held[::2] = 1.                                    # every other row trains; the rest are held out
    model.train()
    with tracking.track():
        model(batch._replace(context_weight=held, loss_weight=held), training=True)
    om = model.surrogate_posterior.online_merge
    rac = model.surrogate_posterior.rac
    seen = (om.s0.sum(0) > 0).sum().item()
    ids = rac._miller_ids(batch.asu_id, batch.hkl).reshape(-1)
    expected = len(torch.unique(ids[(held > 0) & (ids >= 0)]))
    assert seen == expected
