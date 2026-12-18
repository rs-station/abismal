# Using abismal: best practices

Guidance for agents (and people) running abismal on real data. The README covers installation; this file covers
how to get a merge you can trust and how to judge it.

## A standard run

```bash
# Once per model: F_calc for the space group and indexing-ambiguity reference, plus a fixed 5% free set
# (FreeR_flag 0 = free). Reuse the same file for every merge you want to compare.
gemmi sfcalc --dmin=1.5 --to-mtz=model_fcalc_1.5A.mtz model.cif          # needs `pip install gemmi-program`
torchref.uniform-rfree model_fcalc_1.5A.mtz --fresh --dmin 1.5 -o . -q     # writes model_fcalc_1.5A_rfree.mtz

abismal data.stream --dmin 1.5 \
  --reference-mtz model_fcalc_1.5A_rfree.mtz \
  --r-free-mtz model_fcalc_1.5A_rfree.mtz --r-free-value 0 \
  --torchref-pdb model.cif --torchref-wavelength 1.0725 --torchref-frequency 5 \
  --verbosity 2 -o merge
abismal.check_calibration merge
abismal.plot_cchalf merge -o merge/cchalf.png --print
grep -H -E '^R(work|free)=' merge/torchref_*/stdout.txt
```

- Use the release defaults. Most options exist for experiments; changing them without a benchmark usually costs
  quality.
- `--verbosity 2` prints one line per epoch, which is what you want in a log or a SLURM `.out` file.
- The model must be in the data's setting (same axis order and space group as the indexing). abismal and the
  TorchRef worker place it in the data's cell, but they do not reindex it.
- Pass the beam wavelength to `--torchref-wavelength`. It sets f' and f'' in refinement.
- Several streams (or .expt/.refl pairs, or MTZs) given together are merged into one data set.

## Inputs

- **CrystFEL streams** carry no space group. Give one with `--reference-mtz` (preferred) or `--space-group`.
- **Indexing ambiguity** (e.g. P 21 3, P 6x, P 3x, P 4x) is resolved automatically against `--reference-mtz`. Merge
  the raw stream; you do not need ambigator first. To check that it worked, merge once with
  `--disable-index-disambiguation`: that run should refine clearly worse.
- **MTZ inputs** (unmerged, e.g. from XDS/Aimless): abismal takes the first intensity column. Choose one explicitly
  with `--intensity-key` (and optionally `--uncertainty-key`). Profile-fitted intensities (`IPR`) beat summation
  (`I`) in our tests.
- **Anomalous data**: add `--anomalous`. It costs nothing in R_free in our tests, and the worker then reports
  anomalous peaks (`torchref_*/peaks.csv`).

## Resolution and CC½

- abismal writes CC½ every epoch, from two **independent** halves of the images (each image goes to one half by a
  hash of its Miller indices): `merge/asu_<id>_epoch_<n>_cchalf.csv`, and `merge/asu_<id>_final_cchalf.csv` for
  the final output. Read them with `abismal.plot_cchalf merge --print`, or plot them with `-o cchalf.png`.
- **Do not use `abismal.cchalf`.** It is deprecated: its halves are retrained from the posterior fitted to all the
  data, so they are not independent and its CC½ is too high, especially in the outer shells.
- Merge somewhat past the resolution you expect. The final output, `asu_<id>_final.mtz`, is cut automatically
  where CC½ falls below 0.3 (`--final-cchalf`). The `asu_<id>_epoch_<n>.mtz` files are not cut.
- The tables hold two CC½ columns: `cchalf` (Pearson, the conventional one) and `cchalf_spearman` (rank
  correlation). Where they disagree, a few extreme reflections are driving Pearson's. `--final-cchalf-method spearman`
  cuts on Spearman's instead; it runs below Pearson's wherever there is signal, so the same threshold cuts earlier.
- Do not trust a CC½ that rises again in the last shell or two; that is an edge artefact, not signal. Shells past
  the detector's edge are only partly measured.

## Output columns

- `F`, `SIGF`: posterior amplitudes (with a Wilson prior, so weak data are handled). Use these for refinement and
  maps by default.
- `I`, `SIGI`: posterior intensities.
- `IML`, `SIGIML`: a conventional inverse-variance merge of the scaled observations, accumulated during training
  (no Wilson prior). Useful as a cross-check; run it through ctruncate or similar before refining.
- With `--anomalous`, the same columns come as `(+)`/`(-)` pairs.

## Judging a merge

- **Calibration**: `abismal.check_calibration merge` reports the PIT of held-out observations. Ideal values are
  printed beside the measured ones (mean u 0.5, middle half 0.5, tails 0.05).
- **Refinement**: R_free from `--torchref-pdb` (every `--torchref-frequency` epochs and on the final output).
  Compare R factors only between refinements with the same program and version, the same model, and the same free
  set. R factors at different resolution cutoffs are not comparable either.
- **Anomalous**: peak heights in `peaks.csv` for known sites.
- Compare against a conventional merge (partialator, Aimless) refined the same way, not against published numbers.

## Several data sets: `--separate`

- `--separate A B` merges each input into its own ASU and output file (`asu_0_*`, `asu_1_*`), sharing one scale
  model. Use it for light/dark or other paired data where you want difference maps.
- Refinement during training refines ASU 0 only, and difference maps are phased with that model.
- Give every data set identical settings, and refine all outputs with the same protocol and free set.
- The inputs are currently read one after the other, so with the default shuffle buffer the outputs depend on
  input order (the first input refines worse, with a lower Wilson B). Set `--shuffle-buffer-size` to at least
  the total number of images so that every batch mixes all inputs.

## Practical notes

- Bad values in the input (e.g. a `nan` sigma in a stream) are dropped on reading.
- Training time scales with `--epochs` × `--steps-per-epoch`, not with the size of the data. Expect about
  30–90 minutes on one GPU at the defaults.
- On a cluster, activate the environment inside the job script, and request a GPU and about as much RAM as
  the input files take on disk (more for very large streams).
