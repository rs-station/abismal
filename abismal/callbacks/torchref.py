import os
import sys
from abismal.callbacks.base import Callback
from os.path import exists, abspath, basename, dirname, join
from os import mkdir
from subprocess import Popen
from warnings import warn


class TorchRefRunner(Callback):
    """Run torchref refinement periodically on the merged output.

    torchref runs on CPU/GPU through PyTorch, with no external refinement
    program to install, so it works on Colab.

    Each invocation launches ``_torchref_worker.py`` as a detached subprocess.
    The worker is started *by file path* and does not import the abismal
    package. Running it as a separate process means a crash in refinement
    cannot take training down. Refinement runs on CPU by default to avoid
    contending with the training process for GPU memory.

    When the merged data are anomalous the worker also builds an anomalous
    difference map and runs peak finding on it, writing ``peaks.csv`` alongside
    the refined model. That happens automatically -- anomalous data is detected
    from the MTZ columns, so there is no separate flag to enable it.

    With ``num_asus`` > 1 (a ``--separate`` run), each finished refinement of
    ASU ``asu_id`` also phases weighted difference maps between the ASUs of the
    same epoch (see :mod:`abismal.callbacks.difference_map`), written to
    ``diffmaps_<tag>/<on>_minus_<off>.mtz``. ``all_pairs`` makes both orders.
    """

    def __init__(self, output_directory: str, pdb_file: str,
                 epoch_stride: int = 1, asu_id: int = 0,
                 output_prefix: str = 'torchref', device: str = 'cpu',
                 macro_cycles: int = 5, z_score_cutoff: float = 5.,
                 r_free_mtz: str = None, r_free_value: int = None,
                 wavelength: float = None, adp_mode: str = 'auto',
                 adp_aniso_sigma: float = 0.2, rigid_body: bool = True,
                 rigid_body_iter: int = 30, allow_overlap: bool = False,
                 num_cpus: int = 2, refine_xyz: bool = True,
                 num_asus: int = 1, all_pairs: bool = False,
                 *args, **kwargs):
        self.output_prefix = output_prefix
        self.asu_id = asu_id
        self.pdb_file = abspath(pdb_file) if pdb_file is not None else None
        self.epoch_stride = epoch_stride
        self.device = device
        self.macro_cycles = macro_cycles
        self.z_score_cutoff = z_score_cutoff
        self.r_free_mtz = abspath(r_free_mtz) if r_free_mtz is not None else None
        self.r_free_value = r_free_value
        self.wavelength = wavelength
        self.adp_mode = adp_mode
        self.adp_aniso_sigma = adp_aniso_sigma
        self.rigid_body = rigid_body
        self.rigid_body_iter = rigid_body_iter
        self.allow_overlap = allow_overlap
        self.refine_xyz = refine_xyz
        self.num_asus = int(num_asus)
        self.all_pairs = all_pairs
        if num_cpus < 1:
            raise ValueError(f"num_cpus must be at least 1, not {num_cpus}")
        self.num_cpus = num_cpus
        self.output_directory = abspath(output_directory)
        self.processes = []
        # Epoch whose refinement the overlap guard skipped, if that skip is
        # still the most recent one. on_train_end refines it. See there.
        self._skipped_final_epoch = None
        self._train_start = float('inf')

        if not exists(self.output_directory):
            mkdir(output_directory)

    # Concurrent workers tolerated under allow_overlap before saying something.
    # Two is normal on the benchmarks; this is well clear of it.
    OVERLAP_WARN_AT = 4

    def _reap(self, block=False):
        """Collect finished workers, reporting any that failed.

        Called every epoch. Without it `self.processes` grows without bound and
        each finished worker stays a zombie for the length of training -- one
        per epoch at the default `--torchref-frequency 1`.

        A worker failure is otherwise invisible: it writes to `stderr.txt`
        inside its own result directory and training carries on reporting
        success. Surface the returncode instead, once, with the path to look in.
        """
        from abismal.status import refinement
        still_running = []
        for process, result_dir in self.processes:
            if block:
                process.wait()
            elif process.poll() is None:
                still_running.append((process, result_dir))
                continue
            refinement("failed" if process.returncode else "finished", basename(result_dir))
            if process.returncode:
                warn(
                    f"torchref worker for {result_dir} exited with "
                    f"{process.returncode}; see {join(result_dir, 'stderr.txt')}",
                    RuntimeWarning,
                )
            elif self.num_asus > 1:
                self.write_difference_maps(result_dir)
        self.processes = still_running

    def write_difference_maps(self, result_dir):
        """Phase the difference maps between this epoch's ASUs with the refinement in `result_dir`."""
        import logging
        from abismal.callbacks.difference_map import difference_maps
        tag = basename(result_dir).split(f"_asu_{self.asu_id}_", 1)[-1]
        try:
            written = difference_maps(self.output_directory, tag, join(result_dir, "refined.mtz"),
                                      self.num_asus, all_pairs=self.all_pairs)
        except Exception as e:  # a failed map must not end training
            warn(f"difference maps for {tag} failed: {e!r}", RuntimeWarning)
            return
        # Logged, not a `[refinement]` line: the GUI tracks refinements by those, one per result directory.
        logging.getLogger(__name__).info(f"wrote {len(written)} difference map(s) to diffmaps_{tag}")

    def on_train_end(self, logs=None):
        """Wait out the running workers, then refine the final output.

        That is asu_<id>_final.mtz when the MTZ saver wrote one (the final model
        cut at CC1/2, see MtzSaver.save_final), which runs before this. Without
        it, the final epoch is refined if the overlap guard skipped it.

        The final result is the one the run is judged on, so it is the one
        refinement that must not be lost to the overlap guard. Whether it is
        lost is otherwise a coin flip: measured on the banked benchmarks, a
        worker takes 1.33x an epoch on hewl and 0.97x on cxidb_61, so those skip
        roughly every other epoch and whichever way the parity falls decides
        whether the last one ran.

        Blocking here is free -- training is over.
        """
        # Only one written by this run: an output directory reused with
        # --final-cchalf 0 may hold an older one.
        path = self.mtz_file("final")
        final = (self.pdb_file is not None and exists(path)
                 and os.path.getmtime(path) >= self._train_start - 2.)  # file stamps are coarse
        if self.processes or final or self._skipped_final_epoch is not None:
            from abismal.status import status
            status("Waiting for the last refinements to finish")
        self._reap(block=True)
        if final:
            self._skipped_final_epoch = None
            self.run_torchref(None, tag="final")
            self._reap(block=True)
        elif self._skipped_final_epoch is not None:
            epoch = self._skipped_final_epoch
            self._skipped_final_epoch = None
            self.run_torchref(epoch)
            self._reap(block=True)

    def on_train_begin(self, logs=None):
        import time
        self._train_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self._reap()
        if self.pdb_file is None or (epoch + 1) % self.epoch_stride:
            return
        if self.processes and not self.allow_overlap:
            # Remember the most recent skip. If training ends here, on_train_end
            # picks it up rather than leaving the run without its final result.
            self._skipped_final_epoch = epoch
            # Refinement is CPU-bound and can outlast an epoch. Letting runs
            # pile up would put N of them on the box at once, each fighting the
            # others and the trainer for cores, so skip instead. The next
            # multiple of epoch_stride will pick up better-converged data
            # anyway. Set allow_overlap to refine every epoch regardless.
            from abismal.status import refinement
            refinement("skipped", f"{self.output_prefix}_asu_{self.asu_id}_epoch_{epoch + 1}",
                       f"({len(self.processes)} still running)")
            warn(
                f"skipping torchref at epoch {epoch + 1}: "
                f"{len(self.processes)} earlier run(s) still going",
                RuntimeWarning,
            )
            return
        if len(self.processes) >= self.OVERLAP_WARN_AT:
            # Steady-state concurrency is roughly worker_time / epoch_time, so
            # it is self-limiting on the benchmarks (~2 at worst). Well past
            # that means refinement is far slower than an epoch and the workers
            # are contending with each other; say so rather than block, since
            # the caller asked for every epoch.
            warn(
                f"{len(self.processes)} torchref runs already going at epoch "
                f"{epoch + 1}; refinement is much slower than an epoch, so "
                "these are competing for cores. Consider --torchref-frequency.",
                RuntimeWarning,
            )
        self._skipped_final_epoch = None
        self.run_torchref(epoch)

    def mtz_file(self, tag):
        return f"{self.output_directory}/asu_{self.asu_id}_{tag}.mtz"

    def run_torchref(self, epoch, tag=None):
        """Refine asu_<id>_<tag>.mtz, tag epoch_<epoch+1> by default, into <prefix>_asu_<id>_<tag>/."""
        tag = f"epoch_{epoch + 1}" if tag is None else tag
        mtz_file = self.mtz_file(tag)

        result_dir = (
            f"{self.output_directory}/{self.output_prefix}"
            f"_asu_{self.asu_id}_{tag}"
        )
        if not exists(result_dir):
            mkdir(result_dir)

        worker = join(dirname(abspath(__file__)), "_torchref_worker.py")
        # abismal and torchref install into one environment (`abismal[torchref]`),
        # so the training interpreter always has torchref and can run the worker
        # directly. The subprocess is still worth keeping: a crash in refinement
        # cannot take training down with it, and the worker's device and memory
        # stay separate from the training process's.
        command = [
            sys.executable, worker,
            "--mtz", mtz_file,
            "--pdb", self.pdb_file,
            "--out-dir", result_dir,
            "--device", self.device,
            "--macro-cycles", str(self.macro_cycles),
            "--z-score-cutoff", str(self.z_score_cutoff),
        ]
        if self.r_free_mtz is not None:
            command += ["--r-free-mtz", self.r_free_mtz]
            if self.r_free_value is not None:
                command += ["--r-free-value", str(self.r_free_value)]
        if self.wavelength is not None:
            command += ["--wavelength", str(self.wavelength)]
        command += ["--adp-mode", str(self.adp_mode),
                    "--adp-aniso-sigma", str(self.adp_aniso_sigma),
                    "--rigid-body-iter", str(self.rigid_body_iter)]
        if not self.rigid_body:
            command += ["--no-rigid-body"]
        if not self.refine_xyz:
            command += ["--fixed-xyz"]

        stderr = join(result_dir, "stderr.txt")
        stdout = join(result_dir, "stdout.txt")
        with open(stderr, 'w') as e, open(stdout, 'w') as o:
            p = Popen(command, cwd=result_dir, stderr=e, stdout=o, env=self.worker_env())
            self.processes.append((p, result_dir))
        from abismal.status import refinement
        refinement("started", basename(result_dir))

    def worker_env(self):
        """
        The worker's environment: the training process's, with its CPU threads
        limited to `num_cpus` and the GPU hidden when refinement runs on the CPU.

        torch, MKL/OpenBLAS and numba each start a thread pool sized to every
        core they can see; on a shared node that can be far more than the job
        was given, and the refinement then competes with training for them.
        torchref sets those pools itself when imported, from TORCHREF_NUM_THREADS
        or else from SLURM_CPUS_PER_TASK (every core of the job), overwriting
        the others, so it is set too.

        OMP_WAIT_POLICY=PASSIVE stops torch's idle OpenMP workers spinning on
        the cores torchref's own CPU kernels need. torchref's command-line tools
        set it, but importing torchref does not. On a HEWL refinement with
        torchref 0.7.0 it cut wall time by a quarter and CPU time by half, with
        identical results. A value already in the environment is kept.

        `--device cpu` alone is not enough once torch can see a GPU: torchref
        probes for an accelerator and puts some scaler targets on it anyway,
        leaving a refinement split across devices, and the worker opens a CUDA
        context on the card training is using. Under TensorFlow abismal ran
        with CPU-only torch, which hid the problem.
        """
        env = dict(os.environ)
        threads = str(self.num_cpus)
        for var in ("TORCHREF_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[var] = threads
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        if str(self.device) == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        return env
