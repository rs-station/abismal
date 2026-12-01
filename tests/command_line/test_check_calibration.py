"""abismal.check_calibration: the probability integral transform of held-out rows."""
import numpy as np
import pytest
import torch
from scipy import stats

from abismal.command_line import check_calibration as pit
from abismal.likelihood import Ev11Likelihood, NormalLikelihood
from model_helpers import build_small_model, synthetic_batch


def _ev11_data(n=20000, samples=8, seed=0, a=1.5, b=0.2, nu=8., offset=(0., 0.)):
    """
    Observations drawn from the Ev11 plugin predictive, shifted by offset[0] + offset[1]·σ: with no offset their PIT
    under the likelihood returned is exactly uniform.
    """
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n, 1, generator=g, dtype=torch.float64) * 3.
    ipred = p * torch.exp(0.05 * torch.randn(n, samples, generator=g, dtype=torch.float64))
    sig = 0.05 + 0.2 * torch.rand(n, 1, generator=g, dtype=torch.float64)
    L = Ev11Likelihood(a=a, b=b, degrees_of_freedom=nu, fit='heldout')
    L.double()
    loc = ipred.mean(-1) + (offset[0] + offset[1] * sig.reshape(-1))
    scale = torch.sqrt(L.variance(ipred, sig).detach().reshape(-1) + ipred.var(-1, correction=1))
    rng = np.random.default_rng(seed)
    iobs = loc.numpy() + scale.numpy() * stats.t(nu).rvs(size=n, random_state=rng)
    return L, ipred, sig, iobs


def test_plugin_pit_of_calibrated_data_is_uniform():
    L, ipred, sig, iobs = _ev11_data()
    family, loc, scale, ploc, pscale = pit.predictive(L, ipred, sig)
    u = pit.pit_values(family, iobs, ploc, pscale)
    assert stats.kstest(u, 'uniform').pvalue > 1e-3
    s = pit.summarize(u)
    assert abs(s['mean'] - .5) < .01 and abs(s['below5'] - .05) < .006 and abs(s['above95'] - .05) < .006


def test_an_offset_in_the_data_shows_as_a_slope():
    L, ipred, sig, iobs = _ev11_data(offset=(0.05, 1.))
    family, _, _, ploc, pscale = pit.predictive(L, ipred, sig)
    u = pit.pit_values(family, iobs, ploc, pscale)
    assert u.mean() > .55 and np.mean(u < .05) < .03


def test_mixture_pit_averages_the_per_sample_cdfs():
    L, ipred, sig, iobs = _ev11_data(n=50)
    family, loc, scale, _, _ = pit.predictive(L, ipred, sig)
    u = pit.pit_values(family, iobs, loc, scale)
    expect = stats.t(8.).cdf((iobs[:, None] - loc) / scale).mean(-1)
    np.testing.assert_allclose(u, expect)
    assert loc.shape == ipred.shape


def test_other_likelihoods_use_their_own_family():
    ipred = torch.ones(10, 4)
    sig = torch.full((10, 1), 0.5)
    family, loc, scale, ploc, pscale = pit.predictive(NormalLikelihood(), ipred, sig)
    assert family is stats.norm
    np.testing.assert_allclose(scale, 0.5)
    np.testing.assert_allclose(pscale, 0.5)


def test_strata_cover_every_row_once_per_split():
    rng = np.random.default_rng(0)
    n = 1000
    rows = {'u': rng.uniform(size=n), 'p': rng.gamma(1., 5., n), 'sigma': np.ones(n), 'd': rng.uniform(1.5, 10, n),
            'image_isig': rng.uniform(1, 30, n)}
    st = pit.strata(rows)
    assert st[0][0] == 'all' and st[0][2].all()
    for split in ('psig', 'resolution', 'strength'):
        masks = [m for s, _, m in st if s == split]
        assert len(masks) == 4
        np.testing.assert_array_equal(np.sum(masks, 0), 1)
    # p/σ uses fixed edges: everything below 1 is in the first bin.
    first = [m for s, _, m in st if s == 'psig'][0]
    np.testing.assert_array_equal(first, rows['p'] / rows['sigma'] < 1)


def test_collect_sees_every_valid_row_and_detaches_the_observer():
    model = build_small_model()
    batch = synthetic_batch(model, num_images=3, refls_per_image=20)
    rows = pit.collect(model, [batch], 'cpu', rows='test')
    assert model.observer is None
    assert rows['ipred'].shape == (60, model.mc_samples)
    assert len(rows['iobs']) == len(rows['d']) == len(rows['image_isig']) == 60
    with pytest.raises(ValueError, match='held-out'):
        pit.collect(model, [batch], 'cpu', rows='heldout')
    assert model.observer is None


def test_find_checkpoints(tmp_path):
    for e in (0, 1, 2, 10):
        (tmp_path / f'epoch_{e}.pt').touch()
    assert [e for e, _ in pit.find_checkpoints(str(tmp_path), None)] == [10]
    assert [e for e, _ in pit.find_checkpoints(str(tmp_path), ['all'])] == [0, 1, 2, 10]
    assert [e for e, _ in pit.find_checkpoints(str(tmp_path), ['2', '10'])] == [2, 10]
    with pytest.raises(FileNotFoundError):
        pit.find_checkpoints(str(tmp_path), ['5'])
    assert pit.find_checkpoints(str(tmp_path / 'epoch_2.pt'), None)[0][0] == 2



@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_model_on_the_gpu_scores_the_cpu_rows_collect_returns():
    """collect() returns CPU tensors while a checkpoint loaded onto a GPU keeps Ev11's a and b there."""
    L, ipred, sig, iobs = _ev11_data()
    on_cpu = pit.predictive(L, ipred, sig)
    on_gpu = pit.predictive(L.cuda(), ipred, sig)
    for a, b in zip(on_cpu[1:], on_gpu[1:]):
        np.testing.assert_allclose(a, b, rtol=1e-12)
