"""
Estimate cchalf from abismal output. Deprecated: use the CC1/2 tables abismal writes every epoch
(asu_<id>_epoch_<n>_cchalf.csv; plot or print them with abismal.plot_cchalf).
"""

DEPRECATION = (
    "abismal.cchalf is deprecated and will be removed. Its two halves are retrained starting from the posterior "
    "fitted to all the data, so they are not independent and CC1/2 comes out too high (worst at high resolution). "
    "abismal already writes CC1/2 from two independent halves of the images every epoch, in "
    "asu_<id>_epoch_<n>_cchalf.csv and asu_<id>_final_cchalf.csv; use 'abismal.plot_cchalf OUTPUT_DIR --print'."
)

def freeze_all_but_posterior(model):
    """
    Configure `model` so that only the structure factors are refined.
    """
    model.requires_grad_(False)
    model.surrogate_posterior.requires_grad_(True)
    return model


def check_model_file(path):
    """
    Exit with a useful message unless `path` is an abismal checkpoint. This command is easily mistaken for
    abismal.plot_cchalf, which plots the per-epoch shell tables, so point there when given one of those.
    """
    import os
    from abismal.saving import load_args
    hint = ""
    if os.path.isdir(path) or path.endswith(".csv"):
        hint = ("\nTo plot CC1/2 from the shell tables abismal writes every epoch (asu_*_epoch_*_cchalf.csv), use\n"
                f"    abismal.plot_cchalf {path}")
    if os.path.isdir(path):
        raise SystemExit(f"abismal.cchalf takes a model file (an epoch_*.pt checkpoint), not a directory: {path}{hint}")
    if not os.path.exists(path):
        raise SystemExit(f"No such file: {path}")
    try:
        load_args(path)
    except ValueError as e:
        raise SystemExit(
            f"{e}\nabismal.cchalf takes an epoch_*.pt checkpoint from an abismal output directory and retrains "
            f"the structure factors on two half datasets.{hint}")


def main(args=None):
    from argparse import ArgumentParser
    parser = ArgumentParser(__doc__)
    parser.add_argument(
        "model_file", help="A .pt file from an abismal run. The data are read again from the inputs that run used.",
    )
    parser.add_argument(
        "--sf-init", help="An optional .pt file from an abismal run from which to initialize the structure factors", default=None, required=False
    )
    parser.add_argument(
        "--repeats", help="Number of random repeats to conduct. Default is one.", type=int, default=1, required=False
    )
    parser.add_argument(
        "--verbosity", "--keras-verbosity", dest="verbosity", help="0 is silent, 1 shows a progress bar and 2 prints one line per epoch.", type=int, default=1, choices=[0, 1, 2,]
    )
    parser.add_argument(
        "--reference-mtz", type= str, default=None, help='A reference mtz file which will be used to determine the reindexing operator.',
    )
    parser.add_argument(
        "--gpu-id", help="The numerical id of the GPU to use. Ignored when no GPU is available.", type=int, default=0,
    )
    parser.add_argument(
        "--device", help="Run on this PyTorch device, for instance 'cpu' or 'cuda:1'. Overrides --gpu-id.", type=str, default=None,
    )
    parser.add_argument(
        "--compile", "--jit-compile", dest="compile", nargs="?", const="always", default="auto",
        choices=["auto", "always", "never"],
        help="torch.compile the training step: 'auto' (the default) compiles on CUDA GPUs only.",
    )
    parser.add_argument(
        "--precision", default="auto", choices=["auto", "float32", "bfloat16"],
        help="Precision of the scale model's networks. 'auto' (the default) uses bfloat16 on GPUs "
             "that support it natively and float32 elsewhere, whatever the model was trained with.",
    )
    parser = parser.parse_args(args)
    import warnings
    warnings.warn(DEPRECATION, FutureWarning, stacklevel=2)
    check_model_file(parser.model_file)

    from abismal.device import select_device, configure, resolve_compile, resolve_precision
    from abismal.io.manager import DataManager
    from abismal.callbacks import MtzSaver
    from abismal.saving import load_args, load_model, load_optimizer
    from abismal.training import Trainer

    device = select_device(parser.gpu_id, parser.device)
    configure(device)
    precision = resolve_precision(parser.precision, device)
    compile_options = {"dynamic": True} if resolve_compile(parser.compile, device) else None

    refls = []


    for repeat in range(parser.repeats):
        dm = DataManager.from_parser(load_args(parser.model_file))
        half1,half2 = dm.get_half_datasets()

        for half_id,half in enumerate([half1, half2]):
            model = load_model(parser.model_file)
            if parser.sf_init is not None:
                sf_model = load_model(parser.sf_init)
                model.surrogate_posterior.load_state_dict(
                    sf_model.surrogate_posterior.state_dict())

            freeze_all_but_posterior(model)
            model.scale_model.precision = precision
            model.to(device)

            # Same optimizer and hyperparameters, but fresh moments, over the
            # posterior only.
            opt = load_optimizer(parser.model_file, model, state=False)
            if opt is None:
                from abismal.optimizers import Adam
                from abismal.training import parameter_groups
                opt = Adam(parameter_groups(model))

            callbacks = [
                MtzSaver(f"half_{half_id+1}", reference_mtz=parser.reference_mtz, dmin=dm.dmin)
            ]
            trainer = Trainer(model, opt, device=device, callbacks=callbacks, verbose=parser.verbosity, compile=compile_options)
            history = trainer.fit(
                half, 
                epochs=dm.epochs, 
                steps_per_epoch=dm.steps_per_epoch, 
            )

            for asu_id,(asu,ds) in enumerate(zip(model.surrogate_posterior.rac, model.surrogate_posterior.to_datasets())):
                if asu.anomalous:
                    ds = ds.stack_anomalous().dropna()
                ds = ds.reset_index()
                #Make compatible with careless
                ds = ds.rename(columns={
                    'SIGF' : 'SigF',
                    'SIGI' : 'SigI',
                 })
                ds['repeat'] = repeat
                ds['asu_id'] = asu_id
                ds['half'] = half_id
                refls.append(ds)

    import reciprocalspaceship as rs
    refls = rs.concat(refls, check_isomorphous=False).infer_mtz_dtypes()
    refls.write_mtz("abismal_xval.mtz")
    for asu_id,ds in refls.groupby('asu_id'):
        ds.write_mtz(f"abismal_xval_{asu_id}.mtz")
