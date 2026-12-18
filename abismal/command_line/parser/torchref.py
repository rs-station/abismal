title = "torchref"
description = "Arguments for running torchref refinement periodically during optimization."

import argparse
from pathlib import Path
from abismal.command_line.parser.custom_types import list_of_paths


args_and_kwargs = (
    (
        (
            "--torchref-pdb",
        ), {
            "help": "Path to a starting PDB model. When set, torchref refines "
                    "this model against the merged structure factors every "
                    "--torchref-frequency epochs, and finds anomalous peaks when "
                    "the data are anomalous. With --separate, each refinement "
                    "also phases weighted difference maps between the outputs "
                    "(diffmaps_epoch_N/<on>_minus_<off>.mtz: wDF, Phi).",
            "default": None,
            "type": list_of_paths,
        }
    ),

    (
        (
            "--torchref-frequency",
        ), {
            "type": int,
            "default": 1,
            "help": "How often to run torchref in epochs (default=1).",
        }
    ),

    (
        (
            "--r-free-mtz",
        ), {
            "help": "MTZ supplying a fixed R-free set for torchref refinement. "
                    "abismal's merged output carries no R-free flags, so "
                    "without this torchref generates a fresh random set every "
                    "epoch and Rfree cannot be compared across epochs or "
                    "with other refinements. Flags are matched on Miller index.",
            "default": None,
            "type": Path,
        }
    ),

    (
        (
            "--r-free-value",
        ), {
            "help": "Integer flag value marking a FREE reflection in "
                    "--r-free-mtz (the test-set flag value). Inferred automatically when the flag column "
                    "holds only two values; required for multi-bin flag sets "
                    "(e.g. 0-19 with one bin nominated as the test set).",
            "default": None,
            "type": int,
        }
    ),

    (
        (
            "--torchref-wavelength",
        ), {
            "help": "Experimental wavelength in Angstroms, used by torchref for "
                    "the f'/f'' anomalous correction during refinement. Leave "
                    "unset to use torchref's default (1.0). Set to 0 to disable "
                    "anomalous refinement and force a Friedel-merged read.",
            "default": None,
            "type": float,
        }
    ),

    (
        (
            "--torchref-adp-mode",
        ), {
            "help": "ADP parametrization for torchref refinement. 'auto' "
                    "(default) refines anisotropically only with at least 7 work "
                    "reflections per refined parameter, isotropically otherwise. "
                    "'isotropic' or 'anisotropic' overrides it.",
            "default": "auto",
            "choices": ["auto", "isotropic", "anisotropic"],
            "type": str,
        }
    ),

    (
        (
            "--torchref-adp-aniso-sigma",
        ), {
            "help": "Sigma on the deviatoric (anisotropy) channel of torchref's "
                    "SIMU restraint -- the dial that regularizes ADP tensor "
                    "shape, which is where all the extra anisotropic "
                    "parameters live. The default is 0.2. Ignored for "
                    "isotropic runs.",
            "default": 0.2,
            "type": float,
        }
    ),

    (
        (
            "--torchref-allow-overlap",
        ), {
            "help": "Refine every epoch even when an earlier torchref run is "
                    "still going. By default a new run is skipped while one is "
                    "in flight, since refinement is CPU-bound and overlapping "
                    "runs compete for cores -- but that leaves gaps in the "
                    "per-epoch record. Set this when you need a refinement for "
                    "every epoch, such as for a publication figure. Concurrency "
                    "is self-limiting at roughly (refinement time / epoch "
                    "time); a warning is issued if it climbs past 4.",
            "action": "store_true",
        }
    ),

    (
        (
            "--torchref-num-cpus",
        ), {
            "type": int,
            "default": 2,
            "help": "CPU threads each torchref refinement may use (default=2). "
                    "Refinement runs alongside training, so it is kept small by "
                    "default; with torchref 0.7.0 a HEWL refinement took 102 s "
                    "on 1 thread, 65 s on 2 and 60 s on 4.",
        }
    ),

    (
        (
            "--torchref-no-rigid-body",
        ), {
            "help": "Skip the per-chain rigid-body step torchref runs before the macrocycles. It is on by default: "
                    "six parameters per chain cannot overfit, and a model from another crystal form needs it even "
                    "after abismal moves the model into the merged data's cell.",
            "action": "store_true",
        }
    ),

    (
        (
            "--torchref-rigid-body-iter",
        ), {
            "type": int,
            "default": 30,
            "help": "LBFGS iterations per resolution cutoff during torchref's "
                    "rigid-body step (default=30, which is converged for "
                    "corrections of a few tenths of an Angstrom). Raise it if "
                    "the run reports a large rigid-body shift.",
        }
    ),

    (
        (
            "--torchref-fixed-xyz",
        ), {
            "action": "store_true",
            "default": False,
            "help": "Keep the model's coordinates fixed in the torchref refinements, refining only scale and "
                    "B-factors. Coordinates are refined by default, which a model from another crystal or data set "
                    "needs; fix them only for a model already refined against these very data.",
        }
    ),

    (
        (
            "--torchref-refine-xyz",
        ), {
            "action": "store_true",
            "default": False,
            "help": argparse.SUPPRESS,  # coordinate refinement is now the default; kept so older commands run
        }
    ),

    (
        (
            "--torchref-z-score",
        ), {
            "type": float,
            "default": 5.,
            "help": "Z-score cutoff for anomalous peak finding on torchref "
                    "output (default=5.0). Peak finding runs automatically "
                    "whenever the merged data are anomalous.",
        }
    ),
)
