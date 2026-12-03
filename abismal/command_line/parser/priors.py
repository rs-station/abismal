title = "Priors"
description = "Arguments governing the prior distributions"

from abismal.scaling.scaling import ImageScaler

args_and_kwargs = (
    (
        (
            "--kl-weight",
        ),{
            "help": "The strength of the structure factor prior distribution with default 1.0.",
            "default": 1.0,
            "type": float,
        }
    ),

    (
        (
            "--kl-reflection-weights",
        ),{
            "help": "Weight each observation's structure factor KL by its reflection's inverse observation count, "
                    "1/n_h, each image counted once. 'exact': 1/n_h, the ELBO itself, a reflection's prior counting "
                    "once against its n_h likelihood terms (default). 'none': no weight, the prior counting once "
                    "per observation, which over-counts it (for ablations).",
            "default": "exact",
            "choices": ["none", "exact"],
        }
    ),

    (
        (
            "--scale-kl-weight",
        ),{
            "help": "The strength of the scale prior distribution with default 0.03.",
            "default": 0.03,
            "type": float,
        }
    ),

    (
        (
            "--prior-distribution",
        ),{
            "help": "The prior to use for structure factors or intensities.  "
                    "Wilson is the defalt",
            "default": 'Wilson',
            "type": str.lower,
            "choices" : ["wilson", "normal", 'halfnormal'],
        }
    ),

    (
        (
            "--scale-prior-distribution",
        ),{
            "help": "The scale prior to use.  "
                    "lognormal is the defalt",
            "default": 'lognormal',
            "type": str.lower,
            "choices" : ImageScaler.prior_dict.keys(),
        }
    ),

)
