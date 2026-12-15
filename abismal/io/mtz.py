#/usr/bin/env cctbx.python
import numpy as np
import reciprocalspaceship as rs
from abismal.status import status
from .loader import DataLoader, make_record, split_by_image


MTZ_METADATA_KEYS = [
    #'BATCH',
    'BG',
    'SIGBG',
    'FRACTIONCALC',
    'XDET',
    'YDET',
    #'ROT',
    'LP',
    'QE',
    'PARTIAL'
    #'Hobs',
    #'Lobs',
    #'Kobs',
]

def get_first_key_of_type(ds, dtype):
    idx = ds.dtypes == dtype
    if idx.sum() == 0:
        raise ValueError(f"Dataset has no key of type {dtype}")
    key = ds.dtypes[idx].keys()[0]
    return key

class MTZLoader(DataLoader):
    def __init__(
            self, 
            mtz_file, 
            wavelength=1.,
            dmin=None,
            metadata_keys=None, 
            cell=None, 
            spacegroup=None, 
            batch_key=None, 
            intensity_key=None,
            sigma_key=None,
            asu_id=0,
        ):
        # Whether the caller named the columns or left it to auto-detection.
        # The two want opposite behaviour for a key the file lacks: absent keys
        # are the normal case when scanning the canonical list, and a mistake
        # when the user asked for something by name.
        self.explicit_metadata_keys = metadata_keys is not None
        self.metadata_keys = metadata_keys
        if self.metadata_keys is None:
            self.metadata_keys = MTZ_METADATA_KEYS
        super().__init__(len(self.metadata_keys))

        self.wavelength = wavelength
        self.mtz_file = mtz_file
        self.dmin = dmin
        self.cell = cell
        self.spacegroup = spacegroup
        self.asu_id = asu_id

        self.batch_key = batch_key
        self.intensity_key = intensity_key
        self.sigma_key = sigma_key
        self.provided_metadata_keys = [
            'dHKL',
            'Hobs',
            'Lobs',
            'Kobs',
        ]

    def get_dataset(self):
        ds = rs.read_mtz(self.mtz_file)
        missing = [k for k in self.metadata_keys if k not in ds and k not in self.provided_metadata_keys]
        if missing and self.explicit_metadata_keys:
            raise ValueError(
                f"{self.mtz_file}: requested metadata column(s) "
                f"{', '.join(missing)} not present. Dropping them silently would "
                "change the metadata width the scale model sees, so this is an "
                f"error rather than a warning. Columns in this file: "
                f"{', '.join(map(str, ds.columns))}"
            )
        self.metadata_keys = [k for k in self.metadata_keys if k in ds]
        self.metadata_length = len(self.metadata_keys)

        if self.cell is None:
            self.cell = ds.cell
        else:
            ds.cell = self.cell

        if self.spacegroup is None:
            self.spacegroup = ds.spacegroup
        else:
            ds.spacegroup = self.spacegroup

        if self.batch_key is None:
            self.batch_key = get_first_key_of_type(ds, 'B')
        if self.intensity_key is None:
            self.intensity_key = get_first_key_of_type(ds, 'J')
        if self.sigma_key is None:
            # Pair a named intensity with its own uncertainty (IPR -> SIGIPR, I -> SIGI)
            # rather than whichever standard deviation happens to come first.
            paired = "SIG" + str(self.intensity_key)
            if paired in ds and ds[paired].dtype.mtztype == 'Q':
                self.sigma_key = paired
            else:
                self.sigma_key = get_first_key_of_type(ds, 'Q')
        for flag, key in (("--intensity-key", self.intensity_key), ("--uncertainty-key", self.sigma_key)):
            if key not in ds:
                raise ValueError(
                    f"{self.mtz_file}: {flag} {key} is not a column of this file. "
                    f"Columns: {', '.join(map(str, ds.columns))}"
                )
        status(f"Intensities from {self.intensity_key} and {self.sigma_key} in {self.mtz_file}")


        ds.compute_dHKL(True).label_absences(True)
        ds['Hobs'], ds['Kobs'], ds['Lobs'] = ds.get_hkls().T
        ds = ds[~ds.ABSENT]
        if self.dmin is not None:
            ds = ds[ds.dHKL >= self.dmin]
        ds['rowids'] = ds.groupby(self.batch_key).ngroup().to_numpy("int32")
        ds.sort_values("rowids", inplace=True)
        rowids = ds.rowids.to_numpy("int32")

        columns = (
            ds['dHKL'].to_numpy("float32"),
            ds.get_hkls().astype("int32"),
            ds[self.metadata_keys].to_numpy("float32"),
            ds[self.intensity_key].to_numpy("float32"),
            ds[self.sigma_key].to_numpy("float32"),
        )
        # The file is read and filtered eagerly, above, so that cell, space
        # group and metadata_keys are settled (and a bad metadata request has
        # raised) by the time this returns. Only the per-image split is lazy.
        return self._records(rowids, columns)

    def _records(self, rowids, columns):
        for d, hkl, metadata, I, SigI in split_by_image(rowids, *columns):
            yield make_record(self.asu_id, hkl, d, self.wavelength, metadata, I, SigI)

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
