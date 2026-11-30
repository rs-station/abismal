"""
A conventional merge kept alongside training: inverse-variance weighted means of the scaled observations, for the whole
data and for two halves of the images, as exponentially decaying sums per unique reflection.

For an observation I of reflection h on an image with scale s (the scale model's mean, with the per-image factors) and
error-model variance V, the model is I = s·J_h + noise, and the maximum-likelihood estimate of J_h and its variance are

    J_h = Σ s·I/V / Σ s²/V,        Var(J_h) = 1 / Σ s²/V.

Each training step adds its batch to the sums, after multiplying them by γ = exp(-1/τ). τ is the longer of an epoch and
one pass over the images (counted as the images first seen, over the images per batch), so the sums always span the
whole data with the current scales weighted most. An image seen k times within the window counts k times over, which
leaves J_h unchanged but inflates Σ s²/V; the variance is corrected by the decayed number of image visits over the
number of distinct images.

Every image goes to one half, chosen by a hash of its Miller indices (the same on every pass, whatever the shuffle or
the reindexing operator chosen), so the half means are independent merges of disjoint images. Their correlation per
resolution shell is CC½, and w = CC* ² = 2 CC½ / (1 + CC½) is the signal fraction of the full merge in that shell.

The scales were fitted on all the data, so CC½ is slightly optimistic, as it is in any scaling program. Intensities are
on the scale of the output I (the posterior's frame, with its trend).
"""
import numpy as np
import torch


_HASH = (73856093, 19349663, 83492791)


def image_halves(hkl, image_id, num_images):
    """0 or 1 for each image, from an integer hash of its Miller indices (order-independent, so deterministic)."""
    h = hkl.reshape(-1, 3).to(torch.int64)
    r = torch.bitwise_xor(torch.bitwise_xor(h[:, 0] * _HASH[0], h[:, 1] * _HASH[1]), h[:, 2] * _HASH[2])
    total = torch.zeros(num_images, dtype=torch.int64, device=h.device).index_add_(0, image_id, r)
    mixed = total * -7046029254386353131                         # 0x9E3779B97F4A7C15 as a signed int64 (wraps)
    return torch.bitwise_and(torch.bitwise_right_shift(mixed, 31), 1)


def shell_bins(q, nbins):
    """Equal-count shells by q = 1/d², as an index per reflection; and the shells' mean q."""
    order = np.argsort(q)
    b = np.empty(len(q), dtype=int)
    b[order] = np.minimum(np.arange(len(q)) * nbins // max(len(q), 1), nbins - 1)
    centers = np.array([q[b == k].mean() if np.any(b == k) else np.nan for k in range(nbins)])
    return b, centers


class OnlineMerge(torch.nn.Module):
    def __init__(self, rac, steps_per_epoch, nbins=20):
        super().__init__()
        self.rac = rac
        self.steps_per_epoch = steps_per_epoch
        self.nbins = nbins
        n = rac.asu_size
        # Non-persistent: checkpoints keep their format; a resumed run starts its sums afresh.
        self.register_buffer('s0', torch.zeros(2, n, dtype=torch.float64), persistent=False)
        self.register_buffer('s1', torch.zeros(2, n, dtype=torch.float64), persistent=False)
        self.register_buffer('visits', torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer('distinct', torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer('steps', torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer('images', torch.zeros((), dtype=torch.float64), persistent=False)

    def tau(self):
        """The window in steps: the longer of an epoch and one pass over the distinct images seen so far."""
        per_step = (self.images / self.steps.clamp_min(1.)).clamp_min(1.)
        return torch.maximum(torch.as_tensor(float(self.steps_per_epoch), dtype=torch.float64,
                                             device=self.s0.device), self.distinct / per_step)

    @torch.compiler.disable
    @torch.no_grad()
    def update(self, asu_id, hkl, hkl_in, valid, scale, iobs, variance, image_id, num_images, first_pass=None,
               background=0.):
        """
        Add a training batch. `hkl` are the indices under each image's chosen reindexing operator, `hkl_in` the
        observed ones (for the halves), `scale` (reflections, mc samples) the scales with the image factors,
        `variance` (reflections, 1) the error model's, `valid` (reflections, 1) which rows are in the ASU.
        """
        dev = self.s0.device
        # Counts: images per step and distinct images, for the window and the variance correction.
        self.steps += 1.
        self.images += float(num_images)
        if first_pass is not None:
            new = torch.zeros(num_images, dtype=torch.int64, device=dev).scatter_reduce_(
                0, image_id, first_pass.reshape(-1).to(torch.int64), 'amax')
            self.distinct += new.sum().to(torch.float64)
        else:
            self.distinct += float(num_images)
        gamma = torch.exp(-1. / self.tau())
        self.s0 *= gamma
        self.s1 *= gamma
        self.visits.mul_(gamma).add_(float(num_images))

        s = scale.detach().to(torch.float64).mean(-1)
        if torch.is_tensor(background):
            bg = background.detach().to(torch.float64).reshape(len(s), -1).mean(-1)
        else:
            bg = float(background)
        i = iobs.detach().to(torch.float64).reshape(-1) - bg
        v = variance.detach().to(torch.float64).reshape(-1)
        ok = valid.reshape(-1) & torch.isfinite(i) & (v > 0.) & (s > 0.)
        ids = self.rac._miller_ids(asu_id, hkl).reshape(-1)
        ok = ok & (ids >= 0)
        half = image_halves(hkl_in, image_id, num_images)[image_id]
        flat = (half * self.s0.shape[1] + ids.clamp_min(0))[ok]
        w0 = (s * s / v)[ok]
        w1 = (s * i / v)[ok]
        self.s0.view(-1).index_add_(0, flat, w0)
        self.s1.view(-1).index_add_(0, flat, w1)

    @torch.no_grad()
    def merged(self):
        """Full-data I and SIGI per unique reflection (NaN where never observed), as numpy."""
        s0 = self.s0.sum(0)
        s1 = self.s1.sum(0)
        c = (self.visits / self.distinct.clamp_min(1.)).clamp_min(1.)
        I = torch.where(s0 > 0., s1 / s0, torch.nan)
        SIGI = torch.where(s0 > 0., torch.sqrt(c / s0), torch.nan)
        return I.cpu().numpy(), SIGI.cpu().numpy()

    @torch.no_grad()
    def half_means(self):
        s0 = self.s0.cpu().numpy()
        s1 = self.s1.cpu().numpy()
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(s0 > 0., s1 / s0, np.nan)

    def shells(self, asu_id):
        """
        Per-shell CC½, CC*, the signal fraction w = CC*² and CCanom½ for one ASU, as a dict of arrays.
        """
        rac = self.rac
        sel = np.asarray(rac.asu_id.cpu()) == asu_id
        q = 1. / np.asarray(rac.dHKL.cpu(), dtype=float) ** 2
        h = self.half_means()
        both = sel & np.isfinite(h).all(0)
        idx = np.flatnonzero(both)
        b, _ = shell_bins(q[idx], self.nbins)
        cc = np.full(self.nbins, np.nan)
        n = np.zeros(self.nbins, dtype=int)
        dmax = np.full(self.nbins, np.nan)
        dmin = np.full(self.nbins, np.nan)
        for k in range(self.nbins):
            r = idx[b == k]
            n[k] = len(r)
            if len(r) > 2:
                cc[k] = np.corrcoef(h[0, r], h[1, r])[0, 1]
                dmax[k] = 1. / np.sqrt(q[r].min())
                dmin[k] = 1. / np.sqrt(q[r].max())
        ccc = np.clip(cc, 0., 1.)
        w = 2. * ccc / (1. + ccc)
        ccstar = np.sqrt(w)
        ccanom, nanom = self._anomalous_shells(asu_id, h, q, idx, b)
        return dict(dmax=dmax, dmin=dmin, n=n, cchalf=cc, ccstar=ccstar, w=w, ccanomhalf=ccanom, n_anom=nanom)

    def _anomalous_shells(self, asu_id, h, q, idx, b):
        """CC½ of the anomalous differences per shell (acentric Friedel pairs with both halves), NaN if not anomalous."""
        rasu = self.rac.reciprocal_asus[asu_id]
        out = np.full(self.nbins, np.nan)
        nout = np.zeros(self.nbins, dtype=int)
        if not getattr(rasu, 'anomalous', False):
            return out, nout
        dev = self.rac.Hunique.device
        ids = self.rac._miller_ids(torch.full((len(idx), 1), asu_id, device=dev),
                                   -self.rac.Hunique[torch.as_tensor(idx, device=dev)]).cpu().numpy()
        mate = np.full(len(q), -1)
        mate[idx] = ids
        for k in range(self.nbins):
            r = idx[b == k]
            m = mate[r]
            keep = (m > r) & np.isin(m, idx)       # each pair once, both members with both halves
            r, m = r[keep], m[keep]
            nout[k] = len(r)
            if len(r) > 2:
                d0 = h[0, r] - h[0, m]
                d1 = h[1, r] - h[1, m]
                out[k] = np.corrcoef(d0, d1)[0, 1]
        return out, nout
