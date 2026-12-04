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
                    "validation set, and the Ev11 error model's a and b are fitted to them alone; they train nothing "
                    "else. Every image still contributes to the merge. 0 turns this off, which needs "
                    "--fix-error-model or --error-model none.",
            "default": 0.01,
            "type": float,
        }
    ),
)
