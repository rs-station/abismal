title = "Training options"
description = "Options that deal with the specifics of model training"


args_and_kwargs = (
    (
        (
            "--mc-samples",
        ),{
            "help": "The number of monte carlo samples used to estimate gradients with default 32.",
            "default": 32,
            "type": int,
        }
    ),

    (
        (
            "--steps-per-epoch",
        ),{
            "help": "The number of gradient steps in an epoch, which dictates how often output is saved. "
                    "Pass 0 for one pass over the data per epoch, which makes "
                    "epoch length scale with dataset size. The default is 1000.",
            "default": 1000,
            "type": int,
        }
    ),

    (
        (
            "--epochs",
        ),{
            "help": "The number of training epochs to run with default 30.",
            "default": 30,
            "type": int,
        }
    ),

    (
        (
            "--validation-steps",
        ),{
            "help": "Optionally set the number of validation steps run at the close of each epoch.",
            "default": None,
            "type": int,
        }
    ),

    (
        (
            "--test-fraction",
        ),{
            "help": "The fraction of images reserved for validation, instead of --holdout-reflections (set that to "
                    "0 to use this). Default 0.",
            "default": 0., "type": float,
        }
    ),

    (
        (
            "--shuffle-buffer-size",
        ),{
            "help": "The size of the shuffle buffer which randomizes the training data with default 10_000.",
            "default": 10_000,
            "type": int,
        }
    ),

    (
        (
            "--batch-size",
        ),{
            "help": "The size (number of images) in each training batch with default 100.",
            "default": 100,
            "type": int,
        }
    ),

    (
        (
            "--disable-index-disambiguation",
        ),{
            "help": "Disable index disambiguation if applicable to the space group.",
            "action": "store_true",
        }
    ),

    (
        (
            "--early-stopping-patience",
        ),{
            "help": "Stop training once --early-stopping-criterion has not improved for this "
                    "many epochs. Off by default: training runs for --epochs.",
            "type" : int,
            "default": None,
        }
    ),

    (
        (
            "--early-stopping-criterion",
        ),{
            "help": "Which metric to use for early termination.",
            "choices" : ['val_loss', 'val_NLL', 'val_CCpred', 'val_wCCpred', 'KL', 'val_KL'],
            "default": 'val_wCCpred',
        }
    ),

    (
        (
            "--enable-index-ambiguation",
        ),{
            "help": "Randomize the indexing solution by a random twinning operator.",
            "action": "store_true",
        }
    ),

    (
        (
            "--holdout-reflections",
        ),{
            "help": "Hold this fraction of every image's reflections out of training, default 0.01. They are the "
                    "validation set, and the Ev11 error model (--error-model-fit heldout or online) is fitted to them "
                    "alone; they train nothing else. Every image still contributes to the merge. 0 turns this off "
                    "(then use --test-fraction to validate on held-out images, and another --error-model-fit).",
            "default": 0.01,
            "type": float,
        }
    ),
)
