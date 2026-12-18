title = "IO"
description = "Arguments controlling file inputs and outputs."

from pathlib import Path
from abismal.command_line.parser.custom_types import directory


from abismal.io.parallel import available_cpus

args_and_kwargs=(
    (
        (
            "-o",
            "--out-dir",
        ),{
        "help": "The directory in which to output results. The current working directory by default",
        "default": Path("."),
        "type": directory,
        }
    ),

    (
        (
            "--num-cpus",
        ),{
        "help": "How many processes may parse input files in parallel. The default is the number "
        "of CPUs this process may use (its CPU affinity, which srun --cpu-bind sets). Parsing is "
        "split by file for DIALS input and by groups of chunks for CrystFEL .stream files; 1 parses "
        "serially.",
        "default": available_cpus(),
        "type": int,
        }
    ),

    (
        (
            "inputs",
        ),{
            "nargs": '+',
            "help": 'Reflection files: .stream files from CrystFEL, .expt and .refl files from DIALS, or .mtz '
                    'files. Or text files listing them, one path per line (relative paths are relative to the '
                    'list), for more files than a command line holds; any input that is not a reflection file is '
                    'read as a list. With --separate, each list is merged into its own ASU.',
        }
    ),

    (
        (
            "--wavelength",
        ),{
            "type": float,
            "default" : None,
            "help": 'Override the wavelengths inferred from the inputs.',
        }
    ),

    (
        (
            "--reference-mtz",
        ),{
            "type": Path,
            "default" : None,
            "help": 'A reference mtz file which will be used to determine the reindexing operator.',
        }
    ),

    (
        (
            "--final-cchalf",
        ),{
            "type": float,
            "default": 0.3,
            "help": "After training, also write asu_*_final.mtz, cut at the resolution where the online merge's CC1/2 "
                    "first falls below this value (interpolated between shells), and refine it if torchref is in use. "
                    "Default 0.3. 0 turns this off. Needs the online merge; without it the final output is not cut.",
        }
    ),

    (
        (
            "--final-cchalf-method",
        ),{
            "choices": ["pearson", "spearman"],
            "default": "pearson",
            "help": "Which CC1/2 --final-cchalf is applied to. Both are written to the per-epoch tables: Pearson's "
                    "(cchalf, the conventional one) and Spearman's rank correlation (cchalf_spearman), which a few "
                    "outlying reflections cannot drag up or down. Spearman's runs below Pearson's where there is "
                    "signal, so the same threshold cuts a little earlier. Default pearson.",
        }
    ),

    (
        (
            "--separate",
        ),{
        "help": "Merge each input into its own ASU and output file: each .stream or .mtz file, each .expt/.refl "
                "pair, or each list of files. ",
        "action": "store_true",
        }
    ),

    (
        (
            "--separate-friedel-mates",
        ),{
        "help": "Separate the Friedel mates into ASU ID 0 (plus) and 1 (minus). "
                "This option is not compatible with --separate. ",
        "action": "store_true",
        }
    ),

    (
        (
            "--isigi-cutoff",
        ),{
            "type": float,
            "default" : None,
            "help": 'Discard reflections below this I/Sigma threshold.',
        }
    ),

    (
        (
            "--fractional-cell-tolerance",
        ),{
            "type": float,
            "default" : None,
            "help": 'Discard images with cells that deviate from the average or supplied cell by more than this fractional tolerance. ',
        }
    ),

    (
        (
            "--mtz-metadata",
        ),{
            "type": str,
            "default" : None,
            "help": 'Comma-separated list of metadata keys for mtz files. ',
        }
    ),

    (
        (
            "--intensity-key",
        ),{
            "type": str,
            "default" : None,
            "help": 'MTZ column of intensities to merge (e.g. IPR for profile-fitted, I for summation). '
                    'MTZ inputs only. Default: the first intensity column in the file.',
        }
    ),

    (
        (
            "--uncertainty-key",
        ),{
            "type": str,
            "default" : None,
            "help": 'MTZ column of intensity uncertainties (e.g. SIGIPR, SIGI). MTZ inputs only. '
                    'Default: SIG plus the intensity key if the file has it, else the first standard-deviation column.',
        }
    ),
)
