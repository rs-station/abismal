from itertools import chain
import os
from reciprocalspaceship.decorators import spacegroupify,cellify
from abismal.io.pipeline import ImageCache, BatchStream
import logging
import numpy as np
import reciprocalspaceship as rs
from abismal.status import status

logger = logging.getLogger(__name__)

# TODO: refactor this filetype control flow into abismal.io
_file_endings = {
    'refl' : ('.refl', '.pickle'),
    'expt' : ('.expt', '.json'),
    'stream' : ('.stream',),
    'mtz' : ('.mtz',),
}

def _is_file_type(s, endings):
    for ending in endings:
        if s.endswith(ending):
            return True
    return False

def _is_stream_file(s):
    return _is_file_type(s, _file_endings['stream'])

def _is_refl_file(s):
    return _is_file_type(s, _file_endings['refl'])

def _is_expt_file(s):
    return _is_file_type(s, _file_endings['expt'])

def _is_mtz_file(s):
    return _is_file_type(s, _file_endings['mtz'])

def _is_dials_file(s):
    return _is_refl_file(s) or _is_expt_file(s)

def _is_reflection_file(s):
    return any(_is_file_type(s, endings) for endings in _file_endings.values())

def read_file_list(path):
    """
    The reflection files a list file names, one path per line.

    Blank lines and lines starting with '#' are skipped. A relative path is
    relative to the directory holding the list, so a list and its data can be
    moved together. A list names reflection files only, never another list.
    """
    import os
    base = os.path.dirname(os.path.abspath(path))
    files = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if not _is_reflection_file(line):
                raise ValueError(
                    f"{path}, line {n}: {line!r} is not a reflection file. A list names .stream, .mtz or "
                    f".expt/.refl files (one per line), not other lists.")
            files.append(line if os.path.isabs(line) else os.path.join(base, line))
    if not files:
        raise ValueError(f"{path} lists no reflection files.")
    return files


def interleave(iterables, weights):
    """
    Merge `iterables` into one stream, taking from each in proportion to its weight: the next element always comes
    from the iterable furthest behind its share. An exhausted iterable drops out and the others carry on.
    """
    iters = [iter(it) for it in iterables]
    emitted = [0] * len(iters)
    active = [i for i in range(len(iters)) if weights[i] > 0]
    while active:
        i = min(active, key=lambda k: (emitted[k] + 1) / weights[k])
        try:
            item = next(iters[i])
        except StopIteration:
            active.remove(i)
            continue
        emitted[i] += 1
        yield item

def input_groups(inputs, separate=False):
    """
    The inputs as groups of reflection files. With `separate`, group i is merged into ASU i.

    Each input is either a reflection file or a list file naming reflection files (see `read_file_list`); any input
    that is not a reflection file is read as a list. Each list is one group. Bare files are grouped as --separate
    always did: one group per .stream or .mtz file, one per .expt/.refl pair (the i-th .expt with the i-th .refl).
    Without `separate`, there is one group per list, or one group of all the bare files. Lists and bare reflection
    files can't be mixed, because which ASU a bare file belongs to would be ambiguous.
    """
    inputs = [str(f) for f in inputs]
    lists = [f for f in inputs if not _is_reflection_file(f)]
    if lists and len(lists) < len(inputs):
        raise ValueError(
            "Pass either reflection files or lists of them, not both. Not reflection files, so read as lists: "
            + ", ".join(lists))
    if lists:
        return [read_file_list(f) for f in lists]
    if not separate:
        return [inputs]
    if all(_is_dials_file(f) for f in inputs):
        expts = [f for f in inputs if _is_expt_file(f)]
        refls = [f for f in inputs if _is_refl_file(f)]
        return [[e, r] for e, r in zip(expts, refls)]
    return [[f] for f in inputs]

def _split_metadata_keys(value):
    """Turn the CLI's comma-separated string into the list MTZLoader wants.

    Parsed here rather than in DataManager so the manager's own API takes a
    list, which is what `MTZLoader` uses.
    """
    if value is None:
        return None
    keys = [k.strip() for k in value.split(",") if k.strip()]
    return keys or None


def calibrates_on_heldout(args):
    """Whether training batches carry the held-out reflections for the error model: Ev11 fitted outside the ELBO."""
    return bool(getattr(args, 'holdout_reflections', None)) and getattr(args, 'error_model', None) == 'ev11' and \
        not getattr(args, 'fix_error_model', False)


def reference_spacegroup(reference_mtz):
    """The space group of a reference MTZ (--reference-mtz), or None without one or if it records none."""
    if reference_mtz is None:
        return None
    import gemmi
    sg = gemmi.read_mtz_file(str(reference_mtz)).spacegroup
    return None if sg is None else sg.xhm()


def low_symmetry_warning(cell, spacegroup):
    """
    A warning if `spacegroup` is P 1 (or P -1) on a lattice with more symmetry, else None. The merge is then in a
    group that does not average symmetry-equivalent reflections, and every image is tried under each of the
    lattice's settings: slow, and a much harder choice than the true one.
    """
    import gemmi
    sg = gemmi.SpaceGroup(spacegroup) if isinstance(spacegroup, str) else spacegroup
    if sg.number not in (1, 2):
        return None
    ops = gemmi.find_twin_laws(gemmi.UnitCell(*cell.parameters), sg, 3.0, False)
    if len(ops) == 0:
        return None
    return (f"Merging in {sg.xhm()}, but the lattice has more symmetry: each image will be tried in "
            f"{len(ops) + 1} indexing settings. If the crystal's space group is higher, pass --space-group "
            f"(or --reference-mtz with an MTZ in that space group).")


class DataManager:
    """
    A high-level class for managing I/O of reflection data.
    """
    def __init__(self, inputs, dmin, cell=None, spacegroup=None, 
            num_cpus=None, separate=False, wavelength=None,
            test_fraction=0., separate_friedel_mates=False, cell_tol=None, isigi_cutoff=None, 
            shuffle_buffer_size=0, batch_size=100, steps_per_epoch=None, validation_steps=None,
            epochs=30, ambiguate=False, mtz_metadata=None, intensity_key=None, uncertainty_key=None,
            holdout_reflections=None, holdout_calibrate=False, seed=None,
        ):
        if separate_friedel_mates and separate:
            raise ValueError("Cannot combine --separate-friedel-mates and --separate")

        self.inputs = inputs
        self.dmin = dmin
        self.wavelength = wavelength
        self.separate = separate
        self.num_cpus = num_cpus
        self.cell = cell
        self.spacegroup = spacegroup
        self.test_fraction = test_fraction
        self.num_asus = 0
        self.separate_friedel_mates = separate_friedel_mates
        self.cell_tol = cell_tol
        self.isigi_cutoff = isigi_cutoff
        # Explicit MTZ metadata columns, or None to let MTZLoader select the
        # ones from MTZ_METADATA_KEYS that the file actually carries.
        self.mtz_metadata = mtz_metadata
        # MTZ intensity and uncertainty columns, or None for the loader's choice.
        self.intensity_key = intensity_key
        self.uncertainty_key = uncertainty_key
        self.shuffle_buffer_size = shuffle_buffer_size
        self.batch_size = batch_size
        if steps_per_epoch == 0:
            steps_per_epoch = None
        self.steps_per_epoch = steps_per_epoch
        self.validation_steps = validation_steps
        self.epochs = epochs
        self.ambiguate = ambiguate
        # Seeds the shuffle buffers only. None gives a new order every run, as
        # the unseeded tf.data shuffle did. The train/test split and the
        # ambiguation are deterministic regardless.
        self.seed = seed
        self.holdout_reflections = holdout_reflections
        self.holdout_calibrate = holdout_calibrate

    @classmethod
    def from_parser(cls, parser):
        spacegroup = parser.space_group
        if spacegroup is None:
            # An isomorphous reference defines the setting; use its space group too.
            spacegroup = reference_spacegroup(getattr(parser, 'reference_mtz', None))
            if spacegroup is not None:
                status(f"Space group {spacegroup}, from the reference MTZ")
        return cls(
            inputs = parser.inputs,
            mtz_metadata = _split_metadata_keys(parser.mtz_metadata),
            intensity_key = getattr(parser, 'intensity_key', None),
            uncertainty_key = getattr(parser, 'uncertainty_key', None),
            dmin = parser.dmin,
            cell = parser.cell, 
            spacegroup = spacegroup,
            num_cpus = parser.num_cpus,
            separate = parser.separate,
            wavelength = parser.wavelength,
            separate_friedel_mates = parser.separate_friedel_mates,
            cell_tol = parser.fractional_cell_tolerance,
            isigi_cutoff = parser.isigi_cutoff,
            shuffle_buffer_size = parser.shuffle_buffer_size,
            batch_size = parser.batch_size,
            steps_per_epoch = parser.steps_per_epoch,
            validation_steps = parser.validation_steps,
            epochs = parser.epochs,
            ambiguate = parser.enable_index_ambiguation,
            holdout_reflections = getattr(parser, 'holdout_reflections', None),
            holdout_calibrate = calibrates_on_heldout(parser),
            seed = getattr(parser, 'seed', None),
        )

    @property
    def cell(self):
        """Unit cell parameters (a, b, c, alpha, beta, gamma)"""
        return self._cell

    @property
    def spacegroup(self):
        """Crystallographic space group"""
        return self._spacegroup

    @spacegroup.setter
    @spacegroupify("sg")
    def spacegroup(self, sg):
        self._spacegroup = sg

    @cell.setter
    @cellify("uc")
    def cell(self, uc):
        self._cell = uc

    def get_dataset(self):
        """
        The images of all inputs, in input order, as an iterable of records.

        Each record is a tuple of seven numpy arrays (see `DataLoader`). The
        loaders are set up here, which settles `cell`, `spacegroup` and
        `num_asus`, but the files are parsed only as the result is iterated,
        and it can be iterated only once.
        """
        groups = input_groups(self.inputs, self.separate)
        files = [f for group in groups for f in group]
        # With --separate, the files of group i go to ASU i; otherwise everything is ASU 0.
        asu_ids = [i if self.separate else 0 for i in range(len(groups))]
        data = []
        if (self.intensity_key or self.uncertainty_key) and not all(_is_mtz_file(f) for f in files):
            # Streams and DIALS tables have one intensity estimate each; ignoring the
            # flag silently would leave the user believing they had chosen a column.
            raise ValueError("--intensity-key and --uncertainty-key apply to MTZ inputs only")
        if all([_is_stream_file(f) for f in files]):
            from abismal.io import StreamLoader
            for asu_id, group in zip(asu_ids, groups):
                for stream_file in group:
                    loader = StreamLoader(
                        stream_file,
                        cell=self.cell,
                        dmin=self.dmin,
                        asu_id=asu_id,
                        wavelength=self.wavelength,
                        isigi_cutoff=self.isigi_cutoff,
                        cell_tol=self.cell_tol,
                    )
                    if self.cell is None:
                        self.cell = loader.cell
                    data.append((asu_id, loader.get_dataset(num_cpus=self.num_cpus)))

        elif all([_is_dials_file(f) for f in files]):
            # Checked before the loader, not inside it. dxtbx is imported several
            # frames down and after the manager has started work, so a missing
            # DIALS stack otherwise surfaces as a bare ModuleNotFoundError with
            # no hint that the fix is a conda install, or that only these file
            # types need one.
            from abismal.io._dials_check import require_dials

            require_dials(files)

            from abismal.io import StillsLoader
            for asu_id, group in zip(asu_ids, groups):
                # The i-th .expt goes with the i-th .refl, within each group.
                expt_files = [f for f in group if _is_expt_file(f)]
                refl_files = [f for f in group if _is_refl_file(f)]
                if len(expt_files) != len(refl_files):
                    raise ValueError(
                        f"{len(expt_files)} .expt and {len(refl_files)} .refl files"
                        + (f" for ASU {asu_id}" if self.separate else "")
                        + ". They are paired in order, so there must be as many of each.")
                loader = StillsLoader(
                    expt_files, refl_files, self.spacegroup, self.cell, self.dmin, asu_id=asu_id,
                    cell_tol=self.cell_tol, isigi_cutoff=self.isigi_cutoff,
                )
                data.append((asu_id, loader.get_dataset(num_cpus=self.num_cpus)))
            if self.cell is None:
                self.cell = loader.cell
        elif all([_is_mtz_file(f) for f in files]):
            from abismal.io import MTZLoader
            for asu_id, group in zip(asu_ids, groups):
                for mtz in group:
                    loader = MTZLoader(mtz, dmin=self.dmin, cell=self.cell,
                                       spacegroup=self.spacegroup, asu_id=asu_id,
                                       metadata_keys=self.mtz_metadata,
                                       intensity_key=self.intensity_key,
                                       sigma_key=self.uncertainty_key)
                    data.append((asu_id, loader.get_dataset()))
            if self.cell is None:
                self.cell = loader.cell

        else:
            raise ValueError(
                "Couldn't determine input file type. "
                "MTZs, DIALS reflection tables, and CrystFEL streams are supported. "
                "Mixing filetypes is not supported."
            )
        if self.spacegroup is None:
            if getattr(loader, 'spacegroup', None) is not None:
                self.spacegroup = loader.spacegroup
            else:
                # CrystFEL streams record no space group. Merging them in P 1 is almost never what is wanted, and
                # silently doing so made runs slow (every lattice setting tried) and wrong (no symmetry averaging).
                raise ValueError(
                    "The inputs do not record a space group. Pass --space-group, or --reference-mtz with an MTZ "
                    "in the crystal's space group.")
        warning = low_symmetry_warning(self.cell, self.spacegroup)
        if warning is not None:
            logger.warning(warning)
            status("WARNING: " + warning)

        self.num_asus = len(groups) if self.separate else 1
        if self.separate_friedel_mates:
            self.num_asus = 2

        if self.separate and len(groups) > 1:
            # Interleave the ASUs' images in proportion to their inputs' sizes. Chained, every pass would train on
            # all of input 1 and then all of input 2, longer stretches than any shuffle buffer mixes, and anything
            # set early (the frozen input standardization, the first observation counts) would come from input 1
            # alone: the outputs then depended on the order of the inputs.
            weights = [sum(os.path.getsize(f) for f in group) or 1 for group in groups]
            data = interleave([chain.from_iterable([g for a, g in data if a == i]) for i in asu_ids], weights)
        else:
            data = chain.from_iterable(g for _, g in data)
        if self.ambiguate:
            from abismal.io.ambiguation import Ambiguator
            amb = Ambiguator.from_symmetry(self.cell, self.spacegroup)
            data = (amb(i, image) for i,image in enumerate(data))
        return data

    @property
    def repeat_train(self):
        if self.steps_per_epoch is None:
            return False
        return True

    @property
    def repeat_test(self):
        repeat_test = self.validation_steps is not None
        return repeat_test

    def friedelize(self, data):
        """
        Put each reflection in ASU 0 if it is a Friedel plus (or centric) and
        in ASU 1 otherwise, which is what --separate-friedel-mates asks for.
        """
        spacegroup = self.spacegroup
        for image in data:
            hkl = image[1]
            # The TF version looked this up in an anomalous ReciprocalASU. Its
            # flag for a reflection is that of the ASU representative, which
            # shares the reflection's Friedel half, so asking directly is the
            # same thing for every reflection the ASU holds.
            _,isym = rs.utils.hkl_to_asu(hkl, spacegroup)
            is_plus = ((isym % 2) == 1) | rs.utils.is_centric(hkl, spacegroup)
            asu_id = np.where(is_plus, 0, 1).astype(np.int32)[:,None]
            yield (asu_id,) + tuple(image[1:])

    def get_train_test_splits(self, data=None, test_fraction=None, repeat_test=None, repeat_train=None):
        """
        Returns `(train, test)` `BatchStream`s, test None when there is no
        test fraction.

        This returns at once. Parsing starts in a background thread on the
        first iteration of either stream, and training can begin on the first
        images while the rest are parsed. Both streams share one in-memory
        cache of the parsed images, so later passes do not read the files
        again. See `abismal.io.pipeline` for the details.
        """
        if data is None:
            data = self.get_dataset()
        # Held-out reflections are the validation split; an explicit test fraction (abismal.cchalf's half datasets)
        # splits images.
        holdout = self.holdout_reflections and test_fraction is None
        if test_fraction is None:
            test_fraction = self.test_fraction
        if repeat_test is None:
            repeat_test = self.repeat_test
        if repeat_train is None:
            repeat_train = self.repeat_train

        if self.separate_friedel_mates:
            data = self.friedelize(data)

        if holdout:
            return self._reflection_holdout_splits(data, repeat_test, repeat_train)

        cache = ImageCache(data, test_fraction=test_fraction)
        # Distinct seeds so the two shuffles are not the same sequence.
        train_seed = test_seed = None
        if self.seed is not None:
            train_seed, test_seed = [self.seed, 0], [self.seed, 1]

        train = BatchStream(
            cache, 'train', batch_size=self.batch_size,
            shuffle_buffer_size=self.shuffle_buffer_size,
            repeat=repeat_train, seed=train_seed,
        )
        test = None
        if test_fraction > 0.:
            test = BatchStream(
                cache, 'test', batch_size=self.batch_size,
                shuffle_buffer_size=self.shuffle_buffer_size,
                repeat=repeat_test, seed=test_seed,
            )
        return train, test

    def _reflection_holdout_splits(self, data, repeat_test, repeat_train):
        """
        Validate on a fraction of every image's reflections rather than on held-out images. Every image trains on the
        rest of its reflections, so no image is lost to the merge, and each held-out observation is of a structure
        factor and an image the model has otherwise seen. With `holdout_calibrate` the training batches also carry the
        held-out reflections, for the error model to fit on (role 'calibrate').
        """
        cache = ImageCache(data, test_fraction=0.)
        train_seed = test_seed = None
        if self.seed is not None:
            train_seed, test_seed = [self.seed, 0], [self.seed, 1]
        train = BatchStream(
            cache, 'train', batch_size=self.batch_size,
            shuffle_buffer_size=self.shuffle_buffer_size,
            repeat=repeat_train, seed=train_seed,
            holdout_fraction=self.holdout_reflections,
            holdout_role='calibrate' if self.holdout_calibrate else 'train',
        )
        test = BatchStream(
            cache, 'train', batch_size=self.batch_size,
            repeat=repeat_test, seed=test_seed,
            holdout_fraction=self.holdout_reflections, holdout_role='validate',
        )
        return train, test

    def get_half_datasets(self):
        return self.get_train_test_splits(test_fraction = 0.5, repeat_test = self.repeat_train)

