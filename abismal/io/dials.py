#/usr/bin/env cctbx.python
import numpy as np
import gemmi
from .loader import DataLoader, make_record, split_by_image



# Stop estimating the unit cell once every parameter's standard error is at most this fraction of its value (0.01%,
# 0.01 A on a 100 A axis: well inside the crystal-to-crystal scatter of serial data, about 0.1-0.2% on cxidb 81), but
# read at least CELL_MIN_FILES files. See StillsLoader.get_average_cell.
CELL_REL_SE = 1e-4
CELL_MIN_FILES = 20


class StillsLoader(DataLoader):
    """ DIALS stills loader """
    def __init__(self, expt_files, refl_files, spacegroup=None, cell=None, dmin=None, asu_id=0, include_eo=True, cell_tol=None, isigi_cutoff=None):
        self.include_eo = include_eo
        if include_eo:
            super().__init__(6)
        else:
            super().__init__(3)
        # Activates a configured prefix if there is one, and raises with the
        # install instructions if there is not. Here as well as in the data
        # manager because the loader is usable on its own -- constructing it
        # directly otherwise fails on the deferred import below, several lines
        # from anything that explains why.
        from abismal.io._dials_check import require_dials

        require_dials(list(expt_files) + list(refl_files))

        self.expt_files = expt_files
        self.refl_files = refl_files
        self.dmin = dmin
        self.cell_tol = cell_tol
        self.isigi_cutoff = isigi_cutoff
        self.asu_id = asu_id

        self.cell,self.spacegroup = cell,spacegroup
        if self.spacegroup is None:
            self.spacegroup = self.get_space_group(self.expt_files[0])
        if self.cell is None:
            self.cell = self.get_average_cell(self.expt_files)

    @staticmethod
    def _crystal_cells(expt_file):
        """The unit cell parameters of every crystal in one .expt file, as an (n, 6) array."""
        from dxtbx.model.experiment_list import ExperimentListFactory
        elist = ExperimentListFactory.from_json_file(expt_file, check_format=False)
        return np.array([c.get_unit_cell().parameters() for c in elist.crystals()]).reshape(-1, 6)

    @staticmethod
    def get_average_cell(expt_files, rel_se=CELL_REL_SE, min_files=CELL_MIN_FILES, seed=0):
        """
        The mean unit cell over the crystals of `expt_files`, estimated from a random sample of the files.

        cctbx.xfel writes up to hundreds of thousands of small files, and reading them all for the cell took minutes.
        Files are read in a seeded random order until the standard error of every parameter, relative to its value,
        is at most `rel_se`, and at least `min_files` have been read (all of them, if there are fewer). The order is
        random because the cell drifts over a run: on cxidb 81, a fell 0.18% from the first file to the last, ten
        times the 1e-4 target, so the first files alone would give a biased mean.

        Crystals in one file share conditions and are not independent, so the file is the sampling unit: the mean is
        the ratio of the sampled files' parameter sums to their crystal counts, and its standard error the
        ratio estimator's, from the scatter of the per-file sums about it.

        Returns
        -------
            cell : gemmi.UnitCell
        """
        from abismal.status import status
        status("Estimating the unit cell from the DIALS models")
        order = np.random.default_rng(seed).permutation(len(expt_files))
        sums, counts = [], []
        for k, i in enumerate(order, 1):
            cells = StillsLoader._crystal_cells(expt_files[i])
            sums.append(cells.sum(0))
            counts.append(len(cells))
            if k < min(min_files, len(expt_files)) or sum(counts) == 0:
                continue
            S, n = np.array(sums), np.array(counts, dtype=float)
            mean = S.sum(0) / n.sum()
            if k == len(expt_files):
                se = np.zeros(6)
                break
            resid = S - n[:, None] * mean
            se = np.sqrt((resid ** 2).sum(0) / (k * (k - 1))) / n.mean()
            if np.all(se <= rel_se * np.abs(mean)):
                break
        if sum(counts) == 0:
            raise ValueError("The .expt files hold no crystals to take a unit cell from.")
        cell = gemmi.UnitCell(*mean)
        print(f"Average cell: {cell}, from {sum(counts)} crystals in {k} of {len(expt_files)} files "
              f"(largest relative standard error {np.max(se / np.abs(mean)):.1e})")
        return cell

    @staticmethod
    def get_space_group(expt_file):
        """
        The space group of the first crystal in `expt_file`.

        Returns
        -------
            spacegroup :  gemmi.SpaceGroup
        """
        from dxtbx.model.experiment_list import ExperimentListFactory
        elist = ExperimentListFactory.from_json_file(expt_file, check_format=False)
        return gemmi.SpaceGroup(elist.crystals()[0].get_space_group().type().universal_hermann_mauguin_symbol())

    def get_dataset(self, num_cpus=1):
        """
        Lazily convert dials monochromatic stills files to per-image records.

        Returns a generator of 7-tuples of numpy arrays (see `DataLoader`),
        images in file order. With `num_cpus > 1` and several files, the files
        are parsed in a pool of processes (see `abismal.io.parallel`), and each
        file's images are yielded as soon as that file is parsed, without
        waiting for the files after it.
        """
        args = [
            (expt, refl, self.cell, self.spacegroup, self.dmin, self.asu_id,
             self.include_eo, self.cell_tol, self.isigi_cutoff)
            for expt,refl in zip(self.expt_files, self.refl_files)
        ]
        from abismal.io.parallel import ordered_map
        for flat in ordered_map(StillsLoader.dials_to_ragged, args, num_workers=num_cpus):
            yield from self._split_images(flat)

    @staticmethod
    def _split_images(flat):
        """Split one file's flat arrays, sorted by image, into image records."""
        image_ids, *columns = flat
        for record in split_by_image(image_ids, *columns):
            yield make_record(*record)

    @staticmethod
    def dials_to_ragged(expt_file, refl_file, cell, spacegroup, dmin, asu_id, include_eo=True, cell_tol=None, isigi_cutoff=None):
        """
        Convert dials monochromatic stills files to flat numpy arrays.

        Returns `(image_id, asu_id, hkl, d, wavelength, metadata, I, SigI)`,
        one row per reflection, sorted by `image_id`, which numbers the
        surviving images from zero. `StillsLoader._split_images` turns this
        into per-image records. Kept flat so that one array of each kind,
        rather than one per image, crosses between processes.
        """
        # Also here: dials_to_ragged is a staticmethod, and the pool runs it in
        # worker processes that never went through __init__.
        from abismal.io._dials_check import require_dials

        require_dials([expt_file, refl_file])

        from dials.array_family import flex
        from dxtbx.model.experiment_list import ExperimentListFactory 
        table = flex.reflection_table().from_file(refl_file)
        elist = ExperimentListFactory.from_json_file(expt_file, check_format=False)

        idx = flex.size_t(np.array(table['id']))

        table.compute_d(elist)
        table["A_matrix"] = flex.mat3_double( [C.get_A() for C in elist.crystals()] ).select(idx)
        table["s0_vec"] = flex.vec3_double( [e.beam.get_s0() for e in elist] ).select(idx)
        table["wavelength"] = flex.double( [e.beam.get_wavelength() for e in elist] ).select(idx)

        h = table["miller_index"].as_vec3_double()
        Q = table["A_matrix"] * h
        Svec = Q + table["s0_vec"]
        Qobs = table['s0_vec'].norms() * Svec / Svec.norms() - table['s0_vec']

        hkl = np.array(h, dtype='int32')
        d = np.array(table['d'], dtype='float32')
        wavelength = np.array(table['wavelength'], dtype='float32')
        dQ = np.array(Q - Qobs, dtype='float32')
        s1 = np.array(Svec, dtype='float32')
        delpsical = np.array(table['delpsical.rad'])
        xy = s1 #actually xyz
        batch = table['id'].as_numpy_array()
        idx = ~spacegroup.operations().systematic_absences(np.array(h, dtype='int32'))
        bg = np.concatenate((
                np.array(table['background.sum.value'], dtype='float32')[:,None],
                np.sqrt(np.array(table['background.sum.variance'], dtype='float32'))[:,None],
            ), axis=-1,
        )

        I  = np.array(table['intensity.sum.value'], dtype='float32')
        SigI  = np.array(np.sqrt(table['intensity.sum.variance']), dtype='float32')

        if dmin is not None:
            idx &= d >= dmin

        if isigi_cutoff is not None:
            isigi = I / SigI
            idx &= isigi >= isigi_cutoff

        if cell_tol is not None:
            ref_cell = np.array(cell.parameters)
            cells = np.array([C.get_unit_cell().parameters() for C in elist.crystals()])
            frac_diff = np.abs(cells - ref_cell) / ref_cell
            idx &= np.all(frac_diff <= cell_tol, axis=1)[batch]

        hkl = hkl[idx]
        d = d[idx, None]
        wavelength = wavelength[idx, None]
        dQ = dQ[idx]
        xy = xy[idx]
        delpsical = delpsical[idx, None]
        batch = batch[idx]
        I = I[idx, None]
        SigI = SigI[idx, None]
        bg = bg[idx]

        #metadata = [xy, bg, hkl]
        metadata = [xy, bg]
        if include_eo:
            metadata.extend([
                delpsical, dQ,
            ])
        metadata = np.concatenate(metadata, axis=-1)

        # Images are numbered in table order and the table is grouped by
        # experiment id, but make sure: _split_images needs sorted ids. The
        # stable sort keeps each image's reflections in table order.
        batch = np.unique(batch, return_inverse=True)[1].astype(batch.dtype)
        order = np.argsort(batch, kind='stable')
        asu = np.full(len(batch), asu_id, dtype='int32')
        data = (batch, asu, hkl, d, wavelength, metadata, I, SigI)
        data = tuple(x[order] for x in data)

        return data

if __name__=='__main__':
    stream_file = '/mnt/raid/data/xtal/20210615_Neutze_collab/indexing_dark_before_merging_intensities.stream'
    test = np.random.random((1_000, 6))
    mean, variance = StreamLoader.online_mean_variance(test)
    assert np.all(np.isclose(mean, test.mean(0)))
    assert np.all(np.isclose(variance, np.square(test.std(0))))

    for crystal in StreamLoader.to_blocks(stream_file, 'crystal'):
        break

    assert len(crystal) > 0

    cell = StreamLoader.get_average_cell(stream_file)

    geo = StreamLoader.to_blocks(stream_file, 'geometry')
    print(''.join(next(geo)))

    print(StreamLoader.get_wavelength(stream_file))
