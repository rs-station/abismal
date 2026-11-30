import torch
import torch.nn.functional as F
from torch import distributions as td
from abismal import tracking
from abismal.distributions import FoldedNormal,Rice
from abismal.layers.feed_forward import FeedForward, GLUFeedForward, linear, variance_scaling_

def _normalize(x, axis, epsilon=1e-3):
    out = (
        x - x.mean(axis, keepdim=True)
    ) / (
        x.std(axis, keepdim=True, correction=0) + epsilon
    )
    return out

def batch_normalize(x, epsilon=1e-3, weight=None):
    """
    Standardize the columns of `x` with moments over its rows, or over the rows with nonzero `weight`, applied to
    every row either way.
    """
    if weight is None:
        return _normalize(x, 0, epsilon)
    w = weight[:, None]
    n = w.sum()
    mean = (w * x).sum(0, keepdim=True) / n
    std = torch.sqrt((w * (x - mean).square()).sum(0, keepdim=True) / n)
    return (x - mean) / (std + epsilon)

def instance_normalize(x, epsilon=1e-3):
    return _normalize(x, -2, epsilon)

def layer_normalize(x, epsilon=1e-3):
    return _normalize(x, -1, epsilon)

def row_mean(x, weight=None):
    """The mean of `x`, whose last axis runs over reflections, over the rows with nonzero `weight` (all without)."""
    if weight is None:
        return x.mean()
    w = weight.reshape(-1).to(x.dtype)
    x = x.reshape(-1, w.shape[0])
    return (x * w).sum() / (w.sum() * x.shape[0]).clamp_min(1.)

def row_weights(inputs):
    """
    The batch's (context_weight, loss_weight) as float tensors, or None for each the batch does not carry. See
    abismal.io.Batch.
    """
    return tuple(
        None if w is None else w.to(inputs.iobs.dtype)
        for w in (getattr(inputs, "context_weight", None), getattr(inputs, "loss_weight", None))
    )

class DeltaDistribution():
    def __init__(self, loc):
        self.loc = loc

    def rsample(self, *args, **kwargs):
        """Return a tensor that broadcasts as a sample"""
        return self.loc[None,...]

    sample = rsample

def normal_posterior(output, bijector_function):
    loc, scale = output.unbind(-1)
    scale = bijector_function(scale)
    q = td.Normal(loc, scale)
    return q

def pos_normal_posterior(output, bijector_function):
    output = bijector_function(output)
    loc, scale = output.unbind(-1)
    q = td.Normal(loc, scale)
    return q

def log_normal_posterior(output, bijector_function):
    loc, scale = output.unbind(-1)
    scale = bijector_function(scale)
    q = td.LogNormal(loc, scale)
    return q

def folded_normal_posloc_posterior(output, bijector_function):
    output = bijector_function(output)
    loc, scale = output.unbind(-1)
    q = FoldedNormal(loc, scale)
    return q

def folded_normal_posterior(output, bijector_function):
    loc, scale = output.unbind(-1)
    scale = bijector_function(scale)
    q = FoldedNormal(loc, scale)
    return q

def rice_posterior(output, bijector_function):
    output = bijector_function(output)
    loc, scale = output.unbind(-1)
    q = Rice(loc, scale)
    return q

def gamma_posterior(output, bijector_function):
    output = bijector_function(output)
    loc, scale = output.unbind(-1)
    q = td.Gamma(loc, scale)
    return q

def delta_posterior(output, bijector_function):
    loc = output.squeeze(-1)
    q = DeltaDistribution(loc)
    return q

def elog(x):
    """ exponential-logarithmic constraint """
    neg = torch.clamp_max(x, 0.)
    pos = torch.clamp_min(x, 0.)
    return torch.exp(neg) + torch.log1p(pos)

# The priors below keep TFP's positional conventions, which are not always the
# obvious ones: `exponential_prior`'s "scale" is the rate, and `gamma_prior`
# passes (rate, conc) as (concentration, rate).
def cauchy_prior(loc=0., scale=1.):
    return td.Cauchy(loc, scale)

def laplace_prior(loc=0., scale=1.):
    return td.Laplace(loc, scale)

def normal_prior(loc=0., scale=1.):
    return td.Normal(loc, scale)

def lognormal_prior(loc=0., scale=1.):
    return td.LogNormal(loc, scale)

def halfcauchy_prior(loc=0., scale=1.):
    return td.HalfCauchy(scale)

def halfnormal_prior(loc=0., scale=1.):
    return td.HalfNormal(scale)

def exponential_prior(loc=0., scale=1.):
    return td.Exponential(scale)

def foldednormal_prior(loc=0., scale=1.):
    return FoldedNormal(loc, scale)

def gamma_prior(rate=1., conc=1.):
    return td.Gamma(rate, conc)

def _has_analytic_kl(q_type, p_type):
    """Whether torch has a finite, closed form KL divergence for this pair."""
    try:
        fn = td.kl._dispatch_kl(q_type, p_type)
    except NotImplementedError:
        return False
    if fn is NotImplemented:
        return False
    return "infinity" not in fn.__name__

def kl_divergence(q, p, z, epsilon=0.):
    """
    The analytic KL divergence where torch has one, otherwise a Monte Carlo
    estimate from the samples `z` drawn from `q`.

    torch registers some pairs with mismatched support -- a normal posterior
    against an exponential prior, say -- as infinitely divergent. TFP has no
    such entries and abismal has always estimated those pairs by sampling, so
    a non-finite analytic value falls through to the estimate as well.
    """
    if _has_analytic_kl(type(q), type(p)):
        return td.kl_divergence(q, p)
    q_z = q.log_prob(z)
    p_z = p.log_prob(z + epsilon)
    return q_z - p_z
class ImageScaler(torch.nn.Module):
    bijector_dict = {
        'softplus' : F.softplus,
        'elup1' : lambda x : F.elu(x) + 1.,
        'exp' : torch.exp,
        'elog' : elog,
    }
    posterior_dict = {
        'normal' : normal_posterior,
        'gamma' : gamma_posterior,
        'foldednormal' : folded_normal_posloc_posterior,
        'rice' : rice_posterior,
        'lognormal' : log_normal_posterior,
        'delta' : delta_posterior,
        'posnormal' : pos_normal_posterior,
    }
    prior_dict = {
        'cauchy' : cauchy_prior,
        'laplace' : laplace_prior,
        'normal' : normal_prior,
        'halfnormal' : halfnormal_prior,
        'halfcauchy' : halfcauchy_prior,
        'exponential' : exponential_prior,
        'lognormal' : lognormal_prior,
        'foldednormal' : foldednormal_prior,
        'gamma' : gamma_prior,
    }
    def __init__(
            self,
            metadata_length,
            mlp_width=32,
            mlp_depth=20,
            hidden_units=None,
            activation="relu",
            kl_weight=1.,
            epsilon=1e-12,
            ff_epsilon=None,
            share_weights=True,
            prior_name='exponential',
            posterior_name='foldednormal',
            bijector_name='softplus',
            pre_activation=None,
            hkl_to_imodel=False,
            posterior_features=0,
            gated=False,
            output_bias=True,
            dropout=None,
            random_seed=1234,
            batch_normalize=True,
            metadata_noise_factor=0.1,
            precision="float32",
            background_outputs=0,
            prior_mode='fixed',
            prior_detach=True,
        ):
        """
        This function has a lot of overrides, but comes with sensible defaults built in.

        Parameters
        ----------
        metadata_length : int
            The number of metadata columns per reflection.
        mlp_width : int (optional)
            Default 32 neurons. This is referred to as d-model in the CLI / paper
        mlp_depth : int (optional)
            Default 20 layers
        hidden_units : int (optional)
            This defaults to 2*mlp_width
        activation : str (optional)
            The name of an activation function with the default being "relu".
        kl_weight : float (optional)
            The importance of the prior distribution on scales. This parameter is ignored if the posterior is a delta distribution.
        epsilon : float (optional)
            A small constant for numerical stability defaults to 1e-12.
        ff_epsilon : float (optional)
            Epsilon used by the feed forward layers' `pre_activation`, when that is a
            normalizer. Defaults to None, in which case it falls back to `epsilon`.
        share_weights : bool (optional)
            Whether or not share neural network weights between the image model and the scale model.
            The default is True.
        prior_name : str (optional)
            The name of the prior distribution to use.
        posterior_name : str (optional)
            The posterior parameterization to use
        bijector_name : str (optional)
            The bijector to use for parameters that need to be constrained positive
        pre_activation : str (optional)
            Applied to each feed forward layer's input. Either the name of a normalizer
            (a key of `FeedForward.norm_dict`) or an activation name.
        hkl_to_imodel : bool (optional)
            Optionally allow the neural network to access the miller indices while computing the image representation vector.
        posterior_features : int (optional)
            The number of per-reflection features of the current structure factor
            estimates that `forward` receives as `features` and appends to the image
            representation's inputs. The default, 0, uses none.
        gated : bool (optional)
            Optionally use a gated architecture instead of a vanilla residual multilayer perceptron
        output_bias : bool (optional)
            Use bias in the output layer.
        dropout : float (optional)
            Use dropout when pooling reflections.
        random_seed : int (optional)
            Seeds the weight initialization.
        metadata_noise_factor : float (optional)
            The standard deviation of the Gaussian noise added to the metadata. This regularizes
            the model against overfitting on small data sets. The noise is only applied when
            `training` is True. The default is 0.1.
        background_outputs : int (optional)
            Extra outputs of the scale network for a background model (see VariationalMergingModel's `background`).
            When nonzero, `forward` returns (scales, background parameters). The default, 0, adds none.
        prior_mode : str (optional)
            'fixed' (the default): the prior named by `prior_name`, the same for every observation.
            'decoded': each observation's prior is LogNormal(μ, σ²), with μ and log σ decoded from the
            leave-one-out pooled image representation (so from the rest of its image, never from itself), and a
            LogNormal(0, 1) hyperprior on the decoded prior: KL(LogNormal(μ, σ²) || LogNormal(0, 1)), counted once
            per observation, as the fixed prior counts. The decoder starts at μ = 0, σ = 1, where this is the fixed LogNormal(0, 1) prior.
        prior_detach : bool (optional)
            With prior_mode 'decoded', stop the gradient of the pooled representation before the prior decoder
            (the default), so the KL fits the decoder to the posteriors but cannot shape the shared image
            representation to make the prior agree with the posterior.
        precision : str (optional)
            'float32' (the default) or 'bfloat16'. With 'bfloat16' the networks
            run under autocast, which roughly halves their time and activation
            memory on GPUs with bfloat16 tensor cores. Weights, the pooled
            image representation and everything downstream of the networks
            stay in float32.
        """
        super().__init__()
        self.metadata_length = metadata_length
        self.kl_weight = kl_weight
        self.mlp_width = mlp_width
        self.mlp_depth = mlp_depth
        self.epsilon = epsilon
        self.ff_epsilon = ff_epsilon
        self.activation = activation
        self.share_weights = share_weights
        self.prior_name = prior_name.lower()
        self.posterior_name = posterior_name.lower()
        self.bijector_name = bijector_name
        self.pre_activation = pre_activation
        self.hkl_to_imodel = hkl_to_imodel
        self.posterior_features = posterior_features
        self.gated = gated
        self.output_bias = output_bias
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.random_seed = random_seed
        self.batch_normalize = batch_normalize
        self.metadata_noise_factor = metadata_noise_factor
        self.background_outputs = background_outputs
        if prior_mode not in ('fixed', 'decoded'):
            raise ValueError(f"prior_mode must be 'fixed' or 'decoded', not {prior_mode!r}")
        self.prior_mode = prior_mode
        self.prior_detach = prior_detach
        if precision not in ("float32", "bfloat16"):
            raise ValueError(f"precision must be 'float32' or 'bfloat16', not {precision!r}")
        self.precision = precision

        input_bias=False

        if self.hidden_units is None:
            self.hidden_units = 2 * mlp_width
        ffepsilon = epsilon if ff_epsilon is None else ff_epsilon

        # Seed the initialization without disturbing the global stream that the
        # Monte Carlo sampling draws from.
        with torch.random.fork_rng(devices=[]):
            if random_seed is not None:
                torch.manual_seed(random_seed)
            kernel_initializer = lambda w: variance_scaling_(w, mlp_depth**-1.0, 'fan_avg') #FixUp init for early layers

            n = 2
            dimage = metadata_length + n
            if hkl_to_imodel:
                dimage = dimage + 3
            dimage = dimage + posterior_features

            self.input_image = linear(dimage, mlp_width, input_bias, kernel_initializer)
            self.input_scale = linear(metadata_length, mlp_width, input_bias, kernel_initializer) #Should use_bias?

            FF = GLUFeedForward if gated else FeedForward

            def network():
                return torch.nn.Sequential(*[
                    FF(
                        mlp_width,
                        hidden_units=self.hidden_units,
                        activation=self.activation,
                        kernel_initializer=kernel_initializer,
                        use_bias=False,
                        pre_activation=pre_activation,
                        epsilon=ffepsilon,
                    ) for _ in range(mlp_depth)])

            self.image_network = network()
            if share_weights:
                self.scale_network = self.image_network
            else:
                self.scale_network = network()

            self.scale_outputs = 1 if self.posterior_name == 'delta' else 2
            self.output_dense = linear(mlp_width, self.scale_outputs + background_outputs, output_bias, kernel_initializer)

            if prior_mode == 'decoded':
                # Built after everything else, so the other weights initialize as they do without it.
                self.prior_network = FF(
                    mlp_width,
                    hidden_units=self.hidden_units,
                    activation=self.activation,
                    kernel_initializer=kernel_initializer,
                    use_bias=False,
                    pre_activation=pre_activation,
                    epsilon=ffepsilon,
                )
                # (μ, log σ), zero at the start: LogNormal(0, 1), the fixed prior.
                self.prior_dense = linear(mlp_width, 2, True, "zeros")

    def _autocast(self, like):
        return torch.autocast(
            device_type=like.device.type,
            dtype=torch.bfloat16,
            enabled=self.precision == "bfloat16",
        )

    def bijector_function(self, x):
        return self.bijector_dict[self.bijector_name](x) + self.epsilon

    def distribution_function(self, output):
        return self.posterior_dict[self.posterior_name](output, self.bijector_function)

    @staticmethod
    def pool(image, image_id, num_images, weight=None):
        """
        Leave-one-out mean of `image` over the reflections of each image, or over those with `weight` 1 (shape
        (reflections,), 0 or 1): every reflection gets the mean over the others, and one with weight 0 is simply not
        among them.

        Parameters
        ----------
        image : torch.Tensor
            Per-reflection features, shape (reflections, channels)
        image_id : torch.Tensor
            Which image each reflection belongs to, shape (reflections,)
        num_images : int
        """
        if weight is None:
            sums = image.new_zeros((num_images, image.shape[-1])).index_add_(0, image_id, image)
            # index_add rather than bincount, whose output length depends on the
            # data and so breaks the graph under torch.compile.
            counts = image.new_zeros(num_images).index_add_(0, image_id, image.new_ones(image_id.shape))
            num = sums[image_id] - image
            den = (counts[image_id] - 1.).clamp_min(1.)
            return num / den[:, None]
        w = weight.to(image.dtype)
        sums = image.new_zeros((num_images, image.shape[-1])).index_add_(0, image_id, image * w[:, None])
        counts = image.new_zeros(num_images).index_add_(0, image_id, w)
        num = sums[image_id] - image * w[:, None]
        den = (counts[image_id] - w).clamp_min(1.)
        return num / den[:, None]

    def decoded_prior(self, pooled):
        """
        The (μ, σ) of each observation's LogNormal prior, decoded from its leave-one-out pooled image
        representation `pooled`, shape (reflections, d_model); each has shape (reflections,).
        """
        if self.prior_detach:
            pooled = pooled.detach()
        with self._autocast(pooled):
            out = self.prior_dense(self.prior_network(pooled))
        mu, log_sigma = out.float().unbind(-1)
        return mu, torch.exp(log_sigma)

    def _decoded_prior_kl(self, q, z, pooled, weight=None):
        """
        The scale KL with a decoded prior, per observation like the fixed one's: the Monte Carlo
        KL(q || LogNormal(μ, σ²)) plus the hyperprior's KL(LogNormal(μ, σ²) || LogNormal(0, 1)) =
        (μ² + σ² - 1 - ln σ²) / 2, both averaged over observations. Counting the hyperprior per observation
        rather than per image keeps the decoded σ from shrinking to the posteriors' leftover spread, which
        over-tightened the prior and cost anomalous signal (HEWL), and shrinks μ toward 0.
        """
        mu, sigma = self.decoded_prior(pooled)
        shape = q.batch_shape
        p = td.LogNormal(mu.reshape(shape), sigma.reshape(shape))
        kl_obs = row_mean(kl_divergence(q, p, z, self.epsilon), weight)

        kl_hyper = row_mean(0.5 * (mu.square() + sigma.square() - 1.) - torch.log(sigma), weight)
        kl = kl_obs + kl_hyper

        tracking.add_metric(kl_obs.detach(), name='KL_Σobs')
        tracking.add_metric(kl_hyper.detach(), name='KL_Σhyper')
        tracking.add_metric(mu.detach().mean(), name='Σprior_μ')
        tracking.add_metric(mu.detach().std(correction=0), name='Σprior_μsd')
        tracking.add_metric(sigma.detach().mean(), name='Σprior_σ')
        return kl

    def forward(self, inputs, mc_samples=32, training=None, features=None):
        """
        Parameters
        ----------
        inputs : abismal.io.Batch
            Flat, per-reflection tensors and the image each reflection belongs to.
        mc_samples : int
        training : bool
        features : torch.Tensor (optional)
            Per-reflection features of the current structure factor estimates,
            shape (reflections, posterior_features). Required when
            `posterior_features` is nonzero.

        Returns
        -------
        z : torch.Tensor
            Samples of the scale of each reflection, shape (reflections, mc_samples)
        """
        hkl = inputs.hkl
        metadata = inputs.metadata
        iobs = inputs.iobs
        sigiobs = inputs.sigiobs
        image_id = inputs.image_id
        num_images = inputs.num_images
        context, loss_weight = row_weights(inputs)

        if training and self.metadata_noise_factor > 0.:
            noise = self.metadata_noise_factor * torch.randn_like(metadata)
            if context is not None:
                # Rows held out for the error model (context weight 0) keep their clean metadata.
                noise = noise * context[:, None]
            metadata = metadata + noise

        image = [metadata, iobs, sigiobs]
        if self.hkl_to_imodel:
            image.append(0.02 * hkl.to(metadata.dtype))
        if self.posterior_features:
            # They reach only the (leave-one-out) pooled image representation.
            image.append(features.to(metadata.dtype))

        image = torch.cat(image, dim=-1)
        if self.batch_normalize:
            image = batch_normalize(image, weight=context)

        # The scale branch sees the (normalized) metadata columns only.
        scale = image[..., :self.metadata_length]

        with self._autocast(image):
            unpooled_image = self.input_image(image)
            image = self.image_network(unpooled_image)
        # Pool and sum in float32: the leave-one-out mean subtracts each
        # reflection from its image's total, which bfloat16 cannot resolve.
        image = self.pool(image.float(), image_id, num_images, context)

        with self._autocast(image):
            scale_in = self.input_scale(scale) + image
            q_latent = self.scale_network(scale_in)
            q_params = self.output_dense(q_latent)
        q_params = q_params.float()
        background = None
        if self.background_outputs:
            q_params, background = q_params[..., :self.scale_outputs], q_params[..., self.scale_outputs:]

        q = self.distribution_function(q_params)

        z = q.rsample((mc_samples,))

        if not self.posterior_name.lower() == 'delta' and self.kl_weight > 0.:
            if self.prior_mode == 'decoded':
                # Only the rows the likelihood trains on: a held-out row's scale has no data term to balance it.
                kl_div = self._decoded_prior_kl(q, z, image, loss_weight)
            else:
                p = self.prior_dict[self.prior_name]()
                kl_div = kl_divergence(q, p, z, self.epsilon)
                kl_div = row_mean(kl_div, loss_weight)
            tracking.add_loss(self.kl_weight * kl_div)
            tracking.add_metric(kl_div, name='KL_Σ')

        z = z.transpose(0, -1)

        tracking.add_metric(z.mean(), name='Σ_mean')
        tracking.add_metric(z.std(correction=0), name='Σ_std')
        if self.background_outputs:
            return z, background
        return z
