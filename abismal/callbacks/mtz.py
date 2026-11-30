from abismal.callbacks.base import Callback
from os.path import exists, abspath
import reciprocalspaceship as rs
from os import mkdir
import numpy as np

class MtzSaver(Callback):
    def __init__(self, output_directory, reference_mtz=None, dmin=None, *args, **kwargs):
        self.reference_mtz = reference_mtz
        if self.reference_mtz is not None:
            self.reference_mtz = rs.read_mtz(str(reference_mtz))
        self.dmin = dmin
        self.output_directory = abspath(output_directory)

        if not exists(self.output_directory):
            mkdir(output_directory)

    def truncate(self, merged):
        """Cut back to the resolution the user asked for.

        The ASU may extend past dmin to give the reindexing operators somewhere
        to land. Must run *after* reindexing: in a solution that settled on a
        pseudo-symmetric operator, it is precisely those extra reflections that
        carry the outermost shell, and cutting first would throw it away.
        """
        if self.dmin is None:
            return merged
        return merged[merged.compute_dHKL()['dHKL'] >= self.dmin]

    def reindex_dataset(self, merged, anomalous):
        keys = merged.keys()
        if anomalous:
            merged = merged.stack_anomalous()
        def get_first_key_of_dtype(ds, dtype):
            keys = ds.dtypes[ds.dtypes == dtype].keys()
            if len(keys) > 0:
                return keys[0]
            return None

        def calculate_correlation(R, F, SigF=None):
            if SigF is not None:
                ds = R.join(F).join(SigF).dropna()
                x,y,w = ds.to_numpy().T
                w = np.reciprocal(np.square(w))
                return rs.utils.weighted_pearsonr(x, y, w)
            ds = R.join(F).dropna()
            return ds.corr(method='pearson').iloc[0,1]
            
        ref = self.reference_mtz
        refkey = get_first_key_of_dtype(ref, 'F')
        if refkey is None:
            return merged

        best = -1.
        mtz_out = None
        for op in self.model.reindexing_ops:
            op = op.gemmi_op #These are abismal ops. we need gemmi
            reindexed = merged.apply_symop(op).hkl_to_asu(anomalous=anomalous)
            cc = calculate_correlation(ref[[refkey]], reindexed[['F']], reindexed[['SIGF']])
            if cc > best:
                best = cc
                mtz_out = reindexed
        if anomalous:
            mtz_out = mtz_out.unstack_anomalous()
        mtz_out = mtz_out[keys] #reorder columns to match input spec
        return mtz_out

    def on_epoch_end(self, epoch, logs=None):
        self.save_mtz(epoch)

    def save_mtz(self, epoch, seen=True):
        for asu_id,data in enumerate(self.model.surrogate_posterior.to_datasets(seen=seen)):
            if self.reference_mtz is not None:
                anomalous = self.model.surrogate_posterior.rac.reciprocal_asus[asu_id].anomalous
                data = self.reindex_dataset(data, anomalous)
            data = self.truncate(data)
            data.write_mtz(f"{self.output_directory}/asu_{asu_id}_epoch_{epoch+1}.mtz")
            om = self.model.surrogate_posterior.online_merge
            if om is not None:
                import pandas as pd
                table = om.shells(asu_id)
                pd.DataFrame(table).to_csv(f"{self.output_directory}/asu_{asu_id}_epoch_{epoch+1}_cchalf.csv",
                                           index=False, float_format='%.5g')

class FriedelMtzSaver(MtzSaver):
    """
    Save friedelized inputs into a single mtz.
    """
    column_names = (
        'F(+)',
        'SIGF(+)',
        'F(-)',
        'SIGF(-)',
        'E(+)',
        'SIGE(+)',
        'E(-)',
        'SIGE(-)',
        'I(+)',
        'SIGI(+)',
        'I(-)',
        'SIGI(-)',
    )
    def save_mtz(self, epoch, seen=True):
        ds_plus,ds_minus = self.model.surrogate_posterior.to_datasets(seen=seen)
        data = rs.concat((
            ds_plus,
            ds_minus.apply_symop('-x,-y,-z'),
        )).unstack_anomalous()
        data = data[[k for k in self.column_names if k in data]]
        data = self.truncate(data)
        data.write_mtz(f"{self.output_directory}/asu_0_epoch_{epoch+1}.mtz")


