title = "Likelihood"
description = "Arguments affecting the likelihood term in the ELBO estimated by ABISMAL"

from abismal.command_line.parser.custom_types import degrees_of_freedom

args_and_kwargs=(
    (
        (
            "-t",
            "--studentt-dof",
        ),{
            "help": "Degrees of freedom for the t-distributed error model, default 32. A t "
                    "distribution converges to a normal as this goes to infinity, so pass 0, "
                    "inf or none for a normal error model.",
            "type" : degrees_of_freedom,
            "default": 32.,
        }
    ),
    (
        (
            "--error-model",
        ),{
            "help": "'ev11' (the default) learns the Evans (2011) error model Var(I) = a·σ² + b²·(s·Î)², s·Î the "
                    "predicted intensity (detached in the variance), a and b fitted on the held-out reflections "
                    "(--holdout-reflections). 'none' uses the "
                    "reported uncertainties.",
            "default": "ev11",
            "choices": ["none", "ev11"],
        }
    ),
    (
        (
            "--error-model-a",
        ),{
            "help": "--error-model ev11: the starting (or, with --fix-error-model, fixed) a. Default 1.",
            "default": 1., "type": float,
        }
    ),
    (
        (
            "--error-model-b",
        ),{
            "help": "--error-model ev11: the starting (or, with --fix-error-model, fixed) b. Default 0.01.",
            "default": 0.01, "type": float,
        }
    ),
    (
        (
            "--fix-error-model",
        ),{
            "help": "--error-model ev11: hold a and b at --error-model-a and --error-model-b instead of learning them.",
            "action": "store_true",
        }
    ),
)
