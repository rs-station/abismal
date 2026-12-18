from abismal.callbacks.base import Callback
from os.path import exists, abspath
import reciprocalspaceship as rs
import pandas as pd
from os import mkdir
import numpy as np
import logging

logger = logging.getLogger(__name__)


class MtzSaver(Callback):
    """
    Writes asu_<id>_epoch_<n>.mtz after every epoch, with a per-shell table of completeness, multiplicity and (with
    the online merge) CC½ beside it, and a line of the same in the log. After training, writes asu_<id>_final.mtz
    from the final model, cut where CC½ first falls below `final_cchalf` (if it is not None).
    """
    def __init__(self, output_directory, reference_mtz=None, dmin=None, final_cchalf=None, *args,
                 final_cchalf_method='pearson', **kwargs):
        self.final_cchalf = final_cchalf if final_cchalf else None
        # Which CC½ the final cut is found on: Pearson's (cchalf) or Spearman's (cchalf_spearman).
        self.final_cchalf_method = final_cchalf_method
        self.reference_mtz = reference_mtz
        if self.reference_mtz is not None:
            self.reference_mtz = rs.read_mtz(str(reference_mtz))
        self.dmin = dmin
        self.output_directory = abspath(output_directory)

        if not exists(self.output_directory):
            mkdir(output_directory)

    def truncate(self, merged, dmin=None):
        """Cut back to the resolution the user asked for.

        The ASU may extend past dmin to give the reindexing operators somewhere
        to land. Must run *after* reindexing: in a solution that settled on a
        pseudo-symmetric operator, it is precisely those extra reflections that
        carry the outermost shell, and cutting first would throw it away.
        """
        dmin = self.dmin if dmin is None else dmin
        if dmin is None:
            return merged
        return merged[merged.compute_dHKL()['dHKL'] >= dmin].copy()

    def reindex_dataset(self, merged, anomalous):
        keys = merged.keys()
        if anomalous:
            merged = merged.stack_anomalous()
        def get_first_key_of_dtype(ds, dtype):
            keys = ds.dtypes[ds.dtypes == dtype].keys()
            if len(keys) > 0:
                return keys[0]
            return None

        def calculate_correlation(R, F, SigF):
            """
            The 1/SIGF²-weighted correlation of the reference amplitudes R with F, over the Miller indices they share.
            Matched by index alone: the reference is only a guide to the indexing setting, so its cell may differ
            from the data's (a different crystal, temperature or refinement) without making it any less useful.
            """
            ours = pd.DataFrame({'F': F.to_numpy(float), 'SIGF': SigF.to_numpy(float)}, index=F.index)
            theirs = pd.DataFrame({'R': R.to_numpy(float)}, index=R.index)
            ds = theirs.join(ours, how='inner').dropna()
            if len(ds) < 3:
                return np.nan
            x, y, w = ds['R'].to_numpy(), ds['F'].to_numpy(), np.reciprocal(np.square(ds['SIGF'].to_numpy()))
            return rs.utils.weighted_pearsonr(x, y, w)

        ref = self.reference_mtz
        refkey = get_first_key_of_dtype(ref, 'F')
        if refkey is None:
            return merged

        best = -1.
        mtz_out = None
        for op in self.model.reindexing_ops:
            op = op.gemmi_op #These are abismal ops. we need gemmi
            reindexed = merged.apply_symop(op).hkl_to_asu(anomalous=anomalous)
            cc = calculate_correlation(ref[refkey], reindexed['F'], reindexed['SIGF'])
            if cc > best:
                best = cc
                mtz_out = reindexed
        if mtz_out is None:
            # No operator correlates with the reference (no shared reflections): keep the data as merged.
            return merged.unstack_anomalous()[keys] if anomalous else merged
        if anomalous:
            mtz_out = mtz_out.unstack_anomalous()
        mtz_out = mtz_out[keys] #reorder columns to match input spec
        return mtz_out

    def on_epoch_end(self, epoch, logs=None):
        self.save_mtz(epoch)
        self.save_shells(f"epoch_{epoch + 1}", epoch=epoch)

    def on_train_end(self, logs=None):
        self.save_final()

    def shell_table(self, asu_id, dmin=None, nbins=None):
        """
        Per-shell statistics of one ASU to `dmin` (default the merge's dmin), or with `nbins=1` the overall ones (see
        abismal.merging.statistics.shell_table).
        """
        from abismal.merging.statistics import shell_table
        model = self.model
        sp = model.surrogate_posterior
        counts = getattr(model, 'kl_counts', None)
        dmin = self.dmin if dmin is None else dmin
        om = sp.online_merge
        if om is not None:
            return om.shells(asu_id, dmin=dmin, seen=sp.seen, counts=counts, nbins=nbins)
        kw = {} if nbins is None else dict(nbins=nbins)
        return shell_table(sp.rac, asu_id, sp.seen, dmin=dmin, counts=counts, **kw)

    def overall_table(self, asu_id, dmin=None):
        """The overall statistics of one ASU to `dmin`, as a dict of scalars."""
        return {k: v[0].item() for k, v in self.shell_table(asu_id, dmin=dmin, nbins=1).items()}

    def num_asus(self):
        return len(self.model.surrogate_posterior.rac.reciprocal_asus)

    def save_shells(self, tag, epoch=None, dmin=None):
        """
        Write asu_<id>_<tag>_cchalf.csv (or _completeness.csv without the online merge): the shells, then a row of
        overall statistics; and log a summary. `dmin` is an optional per-ASU dict of cuts (default the merge's dmin).
        """
        from abismal.merging.statistics import summary, to_frame
        om = self.model.surrogate_posterior.online_merge
        suffix = 'cchalf' if om is not None else 'completeness'
        for asu_id in range(self.num_asus()):
            d = None if dmin is None else dmin.get(asu_id)
            table = self.shell_table(asu_id, dmin=d)
            overall = self.overall_table(asu_id, dmin=d)
            to_frame(table, overall).to_csv(f"{self.output_directory}/asu_{asu_id}_{tag}_{suffix}.csv",
                                            index=False, float_format='%.5g')
            where = f"Epoch {epoch + 1}, " if epoch is not None else ("Final, " if tag == "final" else "")
            logger.info(where + summary(table, asu_id, self.final_cchalf if d is None else None, overall,
                                        method=self.final_cchalf_method))

    def final_dmin(self, asu_id):
        """
        The resolution to cut the final output at, from CC½ ≥ final_cchalf, and a sentence saying why. Never finer
        than dmin. None (no extra cut) without the online merge, if CC½ never falls below the threshold, or if it is
        already below it in the lowest shell.
        """
        from abismal.merging.statistics import cchalf_cutoff
        if self.model.surrogate_posterior.online_merge is None:
            return None, "no online merge to measure CC1/2 with; not cut"
        thr = self.final_cchalf
        d, why = cchalf_cutoff(self.shell_table(asu_id), thr, self.final_cchalf_method)
        if why == 'unmeasured':
            return None, "CC1/2 could not be measured; not cut"
        if why == 'lowest':
            return None, f"CC1/2 is below {thr:g} even in the lowest shell; not cut"
        if d is None or (self.dmin is not None and d <= self.dmin):
            return None, f"CC1/2 stays at or above {thr:g} to dmin; not cut"
        label = "CC1/2" if self.final_cchalf_method == 'pearson' else "Spearman CC1/2"
        return d, f"cut at {d:.2f} A, where {label} falls to {thr:g}"

    def save_final(self):
        """Write asu_<id>_final.mtz from the final model, cut at CC½ ≥ final_cchalf."""
        if self.final_cchalf is None:
            return
        from abismal.status import status
        dmins = {}
        for asu_id in range(self.num_asus()):
            d, why = self.final_dmin(asu_id)
            dmins[asu_id] = d
            status(f"Final merge, ASU {asu_id}: {why}")
            logger.info(f"Final merge, ASU {asu_id}: {why}")
        self.save_mtz(None, tag="final", dmin=dmins)
        self.save_shells("final", dmin=dmins)

    def save_mtz(self, epoch, seen=True, tag=None, dmin=None):
        """Write asu_<id>_<tag>.mtz, tag epoch_<epoch+1> by default; `dmin` an optional per-ASU dict of cuts."""
        tag = f"epoch_{epoch + 1}" if tag is None else tag
        for asu_id,data in enumerate(self.model.surrogate_posterior.to_datasets(seen=seen)):
            if self.reference_mtz is not None:
                anomalous = self.model.surrogate_posterior.rac.reciprocal_asus[asu_id].anomalous
                data = self.reindex_dataset(data, anomalous)
            data = self.truncate(data, None if dmin is None else dmin.get(asu_id))
            data.write_mtz(f"{self.output_directory}/asu_{asu_id}_{tag}.mtz")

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
    def num_asus(self):
        return 1

    def save_mtz(self, epoch, seen=True, tag=None, dmin=None):
        tag = f"epoch_{epoch + 1}" if tag is None else tag
        ds_plus,ds_minus = self.model.surrogate_posterior.to_datasets(seen=seen)
        data = rs.concat((
            ds_plus,
            ds_minus.apply_symop('-x,-y,-z'),
        )).unstack_anomalous()
        data = data[[k for k in self.column_names if k in data]]
        data = self.truncate(data, None if dmin is None else dmin.get(0))
        data.write_mtz(f"{self.output_directory}/asu_0_{tag}.mtz")


