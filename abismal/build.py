"""
Build an abismal model and its optimizer from command-line arguments.

This is the one place that turns arguments into a model. Training calls it, and
so does `abismal.saving.load_model`, which rebuilds a checkpoint from the
arguments and data facts saved in it before loading its weights. Model classes
therefore need no serialization methods of their own: anything learned or
computed from the data lives in a parameter or buffer, and the state_dict
carries it.
"""
import logging

logger = logging.getLogger(__name__)

FACT_KEYS = ("cell", "spacegroup", "dmin", "num_asus", "metadata_length")


def facts_from(dm, train):
    """
    The properties of the data the model's structure depends on, as plain types:
    the unit cell, space group, resolution limit, number of ASUs and metadata
    length.
    """
    return {
        "cell": list(dm.cell.parameters),
        "spacegroup": dm.spacegroup.xhm(),
        "dmin": float(dm.dmin),
        "num_asus": int(dm.num_asus),
        "metadata_length": int(train.metadata_length),
    }


def _empirical_wilson(WilsonPrior, rac, data, standardize):
    """A Wilson prior with Σ from the data, or a placeholder Σ without data."""
    if data is None:
        return WilsonPrior(rac)
    from abismal.status import status
    status("Estimating the Wilson prior from the data")
    return WilsonPrior.with_empirical_sigma(rac, data, standardize=standardize)


def build_model(args, facts, data=None, precision="float32"):
    """
    Build the `VariationalMergingModel` that `args` describe for data with these
    `facts` (see `facts_from`).

    `data` is the training stream, used only to initialize an empirical Wilson
    prior's Σ. Without it that Σ is a placeholder, which loading a state_dict
    replaces. The arguments and facts are kept on the model as `model.spec`, so
    that `abismal.saving.save_model` can write them next to the weights.
    """
    import gemmi
    import torch
    from abismal.symmetry import ReciprocalASU, ReciprocalASUGraph, merge_dmin
    from abismal.merging import VariationalMergingModel
    from abismal.scaling import ImageScaler
    from abismal.likelihood import StudentTLikelihood, NormalLikelihood, Ev11Likelihood

    cell = gemmi.UnitCell(*facts["cell"])
    spacegroup = gemmi.SpaceGroup(facts["spacegroup"])
    dmin = facts["dmin"]
    num_asus = facts["num_asus"]

    reindexing_ops = ["x,y,z"]
    if not args.disable_index_disambiguation:
        ops = gemmi.find_twin_laws(cell, spacegroup, 3.0, False)
        reindexing_ops = reindexing_ops + [op.triplet() for op in ops]
        logger.info(f"Adding disambiguation operators: {reindexing_ops}")

    # A pseudo-symmetric reindexing operator moves reflections in resolution, so
    # the outermost ones map past dmin and out of the ASU. Build the ASU to
    # wherever the operators can reach and truncate back to dmin when saving.
    # This is a no-op for the identity and for true lattice symmetries.
    merge_dmin_ = merge_dmin(cell, reindexing_ops, dmin)
    if merge_dmin_ < dmin:
        logger.info(
            f"Reindexing operators reach {merge_dmin_:.4f} A from a dmin of "
            f"{dmin} A; merging at {merge_dmin_:.4f} A and truncating to "
            f"{dmin} A on output."
        )

    rasu = []
    anomalous = False if args.separate_friedel_mates else args.anomalous
    logger.info(f"Data are anomalous (True/False): {anomalous}")
    for i in range(num_asus):
        logger.info(f"Adding asu ID: {i}")
        rasu.append(
            ReciprocalASU(
                cell,
                spacegroup,
                merge_dmin_,
                anomalous=anomalous,
            )
        )

    logger.info("Combining reciprocal ASUs as collection")
    rac = ReciprocalASUGraph(
        *rasu,
        parents=args.parents,
        reindexing_ops=args.reindexing_ops,
    )

    posterior_kwargs = {}

    standardize_inputs = True
    if args.prior_distribution in ["wilson", "empirical_wilson"]:
        if args.parents is not None:
            from abismal.prior.structure_factor.wilson import MultiWilsonPrior

            prior = MultiWilsonPrior(
                rac,
                args.prior_correlation,
            )
            posterior_kwargs['independent'] = False
        elif args.posterior_type == "intensity":
            from abismal.prior.intensity.wilson import WilsonPrior
            if args.prior_distribution == 'empirical_wilson':
                prior = _empirical_wilson(WilsonPrior, rac, data, standardize_inputs)
            else:
                prior = WilsonPrior(rac)
        else:
            from abismal.prior.structure_factor.wilson import WilsonPrior
            if args.prior_distribution == 'empirical_wilson':
                prior = _empirical_wilson(WilsonPrior, rac, data, standardize_inputs)
            else:
                prior = WilsonPrior(rac)
        loc_init = prior.flat_distribution().mean
        #scale_init = args.init_scale * loc_init
        scale_init = prior.flat_distribution().stddev
        scale_init = args.init_scale * scale_init
    elif args.prior_distribution == 'auto_wilson':
        from abismal.prior.structure_factor.wilson import AutoWilsonPrior
        prior = AutoWilsonPrior(rac, learn_k=not args.auto_wilson_fixed_scale)
        # As for the flat Wilson prior: start the posteriors at the prior's
        # mean and a scale of init_scale times its standard deviation.
        loc_init = prior.flat_distribution().mean
        scale_init = args.init_scale * prior.flat_distribution().stddev
    elif args.prior_distribution == "normal":
        from abismal.prior.normal import NormalPrior

        prior = NormalPrior(rac)
        loc_init = torch.ones_like(prior.flat_distribution().mean)
        scale_init = args.init_scale * loc_init
        if args.posterior_rank > 1:
            from abismal.prior.normal import MultivariateNormalPrior

            prior = MultivariateNormalPrior(rac)
    elif args.prior_distribution == "halfnormal":
        from abismal.prior.normal import HalfNormalPrior
        prior = HalfNormalPrior(rac)
        loc_init = torch.ones_like(prior.flat_distribution().mean)
        scale_init = args.init_scale * loc_init

    posterior_kwargs.update({
        "rac": rac,
        "loc_init": loc_init,
        "scale_init": scale_init,
        "epsilon": args.epsilon,
    })

    if args.posterior_type == "intensity":
        if args.posterior_distribution == "foldednormal":
            from abismal.surrogate_posterior.intensity import (
                FoldedNormalPosterior as Posterior,
            )
        elif args.posterior_distribution == "rice":
            raise ValueError("Rice distributed intensity posteriors are not supported.")
        elif args.posterior_distribution == "gamma":
            from abismal.surrogate_posterior.intensity.gamma import (
                GammaPosterior as Posterior,
            )
        elif args.posterior_distribution == "lognormal":
            from abismal.surrogate_posterior.intensity.lognormal import (
                LogNormalPosterior as Posterior,
            )
        elif args.posterior_distribution == "nakagami":
            raise ValueError("Nakagami distributed intensity posteriors are not supported.")
        elif args.posterior_distribution == "normal":
            if args.posterior_rank == 1:
                from abismal.surrogate_posterior.intensity.normal import (
                    NormalPosterior as Posterior,
                )
            else:
                from abismal.surrogate_posterior.intensity.normal import (
                    MultivariateNormalPosterior as Posterior,
                )

                posterior_kwargs["rank"] = args.posterior_rank
    elif args.posterior_type == "structure_factor":
        if args.posterior_distribution == "foldednormal":
            from abismal.surrogate_posterior.structure_factor.folded_normal import (
                FoldedNormalPosterior as Posterior,
            )
        elif args.posterior_distribution == "rice":
            from abismal.surrogate_posterior.structure_factor.rice import (
                RicePosterior as Posterior,
            )
        elif args.posterior_distribution == "nakagami":
            from abismal.surrogate_posterior.structure_factor.nakagami import (
                NakagamiPosterior as Posterior,
            )
        elif args.posterior_distribution == "lognormal":
            from abismal.surrogate_posterior.structure_factor.lognormal import (
                LogNormalPosterior as Posterior,
            )
        elif args.posterior_distribution == "normal":
            if args.posterior_rank == 1:
                from abismal.surrogate_posterior.structure_factor.normal import (
                    NormalPosterior as Posterior,
                )
            else:
                from abismal.surrogate_posterior.structure_factor.normal import (
                    MultivariateNormalPosterior as Posterior,
                )

                posterior_kwargs["rank"] = args.posterior_rank

    surrogate_posterior = Posterior(**posterior_kwargs)
    if args.posterior_trend != 'none':
        from abismal.surrogate_posterior.trend import ResolutionTrend
        surrogate_posterior.trend = ResolutionTrend(rac, args.posterior_trend, args.posterior_trend_knots, args.posterior_trend_aniso,
                                                     args.posterior_trend_anchor)

    if getattr(args, 'online_merge', False) and surrogate_posterior.independent:
        # Only independent posteriors: the dependent (multivariate) path does not keep the merge.
        from abismal.merging.online_merge import OnlineMerge
        surrogate_posterior.online_merge = OnlineMerge(rac, args.steps_per_epoch)

    scale_model = ImageScaler(
        metadata_length=facts["metadata_length"],
        mlp_width=args.d_model,
        mlp_depth=args.layers,
        hidden_units=max(1, round(args.d_model * args.hidden_multiplier)),
        activation=args.activation,
        kl_weight=args.scale_kl_weight,
        epsilon=args.epsilon,
        ff_epsilon=args.ff_epsilon,
        prior_name=args.scale_prior_distribution,
        posterior_name=args.scale_posterior_distribution,
        bijector_name=args.scale_posterior_bijector,
        pre_activation=args.pre_activation,
        gated=args.gated,
        dropout=args.dropout,
        batch_normalize=args.batch_normalize,
        metadata_noise_factor=args.metadata_noise_factor,
        precision=precision,
        share_weights=True,
        posterior_features=2 if args.posterior_features else 0,
        background_outputs={'none': 0, 'offset': 1, 'latent': 2}[args.background],
        prior_mode=getattr(args, 'scale_prior_mode', 'decoded'),
        prior_detach=getattr(args, 'scale_prior_detach', True),
    )

    if args.error_model == 'ev11' and args.error_model_fit == 'heldout' and not args.fix_error_model \
            and not getattr(args, 'holdout_reflections', None):
        raise ValueError("--error-model-fit heldout trains a and b on the held-out reflections: it needs "
                         "--holdout-reflections > 0 (or another --error-model-fit)")
    if args.error_model == 'ev11':
        likelihood = Ev11Likelihood(a=args.error_model_a, b=args.error_model_b, degrees_of_freedom=args.studentt_dof,
                                    detach=args.error_model_detach, fixed=args.fix_error_model,
                                    fit=args.error_model_fit, burnin_steps=args.error_model_burnin * args.steps_per_epoch,
                                    decay_steps=args.error_model_decay, fit_b=not args.error_model_fit_a_only,
                                    learn_dof=args.error_model_learn_dof,
                                    form=getattr(args, 'error_model_form', 'ev11'))
    elif args.studentt_dof is not None:
        likelihood = StudentTLikelihood(args.studentt_dof)
    else:
        likelihood = NormalLikelihood()

    model = VariationalMergingModel(
        scale_model,
        surrogate_posterior,
        prior=prior,
        likelihood=likelihood,
        mc_samples=args.mc_samples,
        kl_weight=args.kl_weight,
        kl_reflection_weights=args.kl_reflection_weights,
        reindexing_ops=reindexing_ops,
        standardize=standardize_inputs,
        background=None if args.background == 'none' else args.background,
        background_prior_width=args.background_prior_width,
        background_sigma_column=args.background_sigma_column,
    )

    model.spec = {"args": dict(vars(args)), "facts": dict(facts)}
    return model


def build_optimizer(args, model):
    """The optimizer `args` describe, over `model`'s trainable parameters."""
    from abismal.training import cosine_decay, parameter_groups, piecewise_constant

    # getattr: checkpoints saved before --lr-schedule existed rebuild their optimizer with the step schedule.
    schedule = getattr(args, "lr_schedule", "step")
    if args.learning_rate_final is None and schedule != "step":
        raise ValueError(f"--lr-schedule {schedule} needs --learning-rate-final")
    if args.learning_rate_final is not None and schedule == "cosine":
        learning_rate = cosine_decay(
            args.epochs * args.steps_per_epoch, args.learning_rate, args.learning_rate_final
        )
    elif args.learning_rate_final is not None:
        # The TF version built this schedule and then handed the optimizer the
        # constant rate anyway, so --learning-rate-final did nothing.
        burnin = args.burnin
        if burnin is None:
            # Two thirds of training. With --steps-per-epoch 0 an epoch is one pass over
            # the data, whose length isn't known here, so the rate stays constant.
            total = args.epochs * args.steps_per_epoch
            burnin = 2 * total // 3 if total > 0 else None
        if burnin is None:
            logger.warning("--steps-per-epoch 0 leaves the training length unknown; pass --burnin "
                           "to drop the learning rate. Keeping it constant at --learning-rate.")
            learning_rate = args.learning_rate
        else:
            learning_rate = piecewise_constant(
                burnin, args.learning_rate, args.learning_rate_final
            )
    else:
        learning_rate = args.learning_rate

    optimizer_kwargs = {
        "learning_rate": learning_rate,
        "beta_1": args.beta_1,
        "beta_2": args.beta_2,
        "epsilon": args.adam_epsilon,
        "clipnorm": args.clipnorm,
        "clipvalue": args.clip,
        "global_clipnorm": args.global_clipnorm,
        # getattr: checkpoints saved before the flag existed rebuild their optimizer without it.
        "per_entry_bias_correction": getattr(args, "per_reflection_bias_correction", False),
    }
    from abismal.optimizers.optimizer_dict import optimizer_dict

    # Passed only when set, so every optimizer keeps its own default -- notably
    # AdamW's 0.004, which an unconditional None would silently turn back into
    # plain Adam.
    if args.weight_decay is not None:
        optimizer_kwargs['weight_decay'] = args.weight_decay

    Optimizer = optimizer_dict[args.optimizer]

    return Optimizer(parameter_groups(model), **optimizer_kwargs)
