# Output versions

An output version names one version of a model's outputs: the code that makes them, from
the adapter and the engine to the preprocessing and the locked dependencies. The table in
`robin_models/output_versions.py` gives each model's current version. A version goes up
in the change that changes that model's outputs, for any reason. A change that leaves the
outputs the same keeps the version. A run freezes the versions it uses, so outputs made
under an older version show as out of date.

Each bump adds an entry here, in the same change. An entry gives the date, the commit,
the cause, how the outputs changed and by how much, and what the change means for
outputs made under the version before. Entries are newest first for each model, and the
models are in the table's order.

## model:owl/v4 version 3

- **Date:** 2026-11-19
- **Commit:** 563149d
- **Cause:** a dependency. OWL makes its spectrograms with sox_numpy 0.1 in place of
  sox_tensorflow 0.1.3. sox_numpy keeps 0.1.3's algorithm, with NumPy's rfft in place of
  TensorFlow's. Its pixels differ from 0.1.3's in about 0.002% of its test pixels, always
  by one level. Its agreement with the `sox` binary is as good as 0.1.3's or better (see
  sox_numpy's README). The adapter also sets `OMP_NUM_THREADS=1` unless it is set, which
  does not change the pixels.
- **Outputs:** on the CPU, in the 14 cases of the check (worker image, linux/amd64), the
  windows and labels are the same. Most scores change, by at most 8.4e-4 on the 3 real
  recordings (3,969 windows) and at most 4.7e-6 on the 11 made files. No window's top
  label changes. Silence gives the same scores. On a T4 GPU worker, on the 3 AGCA1
  9-hour recordings (8,100 windows, top 5 scores each), the top 5 labels of each window
  are the same, and the scores change by at most 1.0e-3. No window's top label changes.
- **Old outputs:** version 2 scores differ from version 3 scores by the amounts above.

## model:owl/v4 version 2

- **Date:** 2026-11-18
- **Commit:** 0ace788
- **Cause:** the adapter. OWL moved to the shared window loop, and makes its
  spectrograms on the CPU on every worker. Before, it made them on the GPU of a GPU
  worker.
- **Outputs:** on the CPU, the scores files had equal bytes in all 14 cases of the check
  (3 real recordings and 11 made files, at 8 to 96 kHz). On a GPU worker, nobody proved
  that the scores stayed the same, so the version went up.
- **Old outputs:** version 1 outputs made on the CPU are the same as version 2 outputs.
  Version 1 outputs made on a GPU worker can differ.

## model:owl/v4 version 1

- **Date:** 2026-10-09
- **Commit:** 6378ee4
- **Cause:** the first version, when the table was added.
- **Outputs:** none before.
- **Old outputs:** none before.

## model:birdnet/v2p4 version 1

- **Date:** 2026-10-09
- **Commit:** 6378ee4
- **Cause:** the first version, when the table was added.
- **Outputs:** none before.
- **Old outputs:** none before.

## model:perch/v1p8 version 4

- **Date:** 2026-12-07
- **Commit:** the commit that adds this entry.
- **Cause:** the adapter and the shared window loop. The silence check now reads each
  window's own frames at the file's rate, mixed down by the channel mean, before any
  resampling. Before, it read the row that the model gets, after resampling to 32 kHz.
  Resampling leaves a small ripple on a constant that is not 0, and carries a ripple
  from sound into the window of zeros next to it. So in a file that is not at 32 kHz,
  such windows were not silent, and Perch scored the ripple, scaled to a peak of 0.25.
  A last window that the file cuts short is silent only if its frames are all 0. The
  model still runs on every row of each batch, as before.
- **Outputs:** in a file that is resampled, these windows are now silent, with no
  scores, no embedding and no detections: a window of a constant that is not 0, and a
  window of zeros next to sound. Every other window has the same scores and embedding
  as in version 3. A file at 32 kHz does not change.
- **Old outputs:** version 3 outputs are the same as version 4 outputs, except in such
  windows, where version 3 has outputs made from the ripple. No version 3 run has been
  exported.
- **Reference check:** `robin-parity-checks` at commit `41d84fe`,
  `results/2026-12-07-perch-silent-file-rate/`. The audio is the 84 files of the version
  3 check, and 8 copies of one clip at 48 kHz and 44.1 kHz with zeros to the end, a gap
  of zeros, a level of 0.1, and one 16-bit step, compared with `perch-hoplite` 1.0.2.
  The check ran on Robin `4742fa6` with this change uncommitted (the diff without this
  file has sha256 `a90d464112566b8bc967877f2808149cc4b2f1dd6cd829a54632bb12a75281f9`).
  It passed on the default bounds: 497 full windows judged, 0 failures, a largest score
  difference of 8e-6, and a lowest cosine of 1.000000. The 49 windows that are constant
  at the file's rate are absent on Robin's side and inside its silent ranges. Against a
  version 3 run of the same 92 files, 22 windows differ, in the 8 new copies. Each is
  silent in version 4 and constant at the file's rate. Every other window is exactly
  equal. After review, names, docstrings and the form of two branches changed, and no
  behavior. The final diff without this file has sha256
  `65560002cb24690b5fa4c4d664074ff976fa8d993065d78ba6163207a5b1cff3`. Robin on that diff
  gave exactly the same outputs and silent ranges for all 638 windows of the 92 files.

## model:perch/v1p8 version 3

- **Date:** 2026-12-07
- **Commit:** the commit that adds this entry.
- **Cause:** the adapter. It now marks a window silent when its samples are all equal,
  on the raw row before normalisation, with no amplitude threshold. A silent window gets
  no scores, no embedding and no detections. The recording's coverage records the
  silent windows: their count, and their time ranges with neighbouring windows merged.
  A quiet window that is not constant is not silent. The model still runs on every row
  of each batch, as before.
- **Outputs:** every window that is not silent has the same scores and embedding as in
  version 2. A silent window has no rows. Before, it got Perch's fixed output for
  silence: 444 labels at 0.1 or more, and one fixed embedding. A recording whose windows
  are all silent has no scores, embeddings or detections file, and a head run skips it
  as `input_all_silent`. An embeddings file with silent windows has the header key
  `robin.silent_windows`, so its bytes differ from version 2.
- **Old outputs:** version 2 outputs are the same as version 3 outputs for every window
  that is not silent. Their silent windows hold Perch's output for silence, which can
  add millions of false detections in a recording that ends in digital silence.
  Withdraw version 2 runs before an export, and run them again on version 3. This
  includes the outputs of heads over version 2 embeddings.
- **Reference check:** `robin-parity-checks` at commit `a65060e`,
  `results/2026-12-07-perch-silent/`. The audio is the 14 SoundHub clips and 70 copies at
  44.1 kHz, 32 kHz, two channels, 24-bit, and 3 s, compared with `perch-hoplite` 1.0.2.
  The check ran on Robin `e370a66` with this change uncommitted (the diff without this
  file has sha256 `564f3ed1329cfc38a34944a84938e18a42467f183b8e0ae87a4301a0df439ed2`).
  It passed on the default bounds: 469 full windows judged, 0 failures, a largest score
  difference of 8e-6, and a lowest cosine of 1.000000. The 21 constant windows of `seg09`
  and its copies are absent on Robin's side and inside its silent ranges. Every other
  window equals the version 2 run of 2026-12-03 exactly.

## model:perch/v1p8 version 2

- **Date:** 2026-12-03
- **Commit:** the commit that adds this entry.
- **Cause:** the adapter. It now normalises each 5 s window before the model, as Perch's
  authors do: it subtracts the window's mean, then scales the window to a peak of 0.25,
  in float32. A window whose samples are all equal reaches the model as zeros. Before,
  the adapter gave the model each window as it was read.
- **Outputs:** every Perch score and embedding changes, because every window reaches the
  model at another level. Quiet windows change most. Given raw, a quiet window was close
  to silence and got Perch's fixed output for silence, with hundreds of labels at 0.1 or
  more. Normalised, it gets ordinary scores. On the 14 SoundHub clips of the reference
  check, the quiet night windows had 364 labels at 0.1 or more each, and now have 0.1.
  Digital silence still gets Perch's output for silence (444 labels at 0.1 or more).
- **Old outputs:** version 1 outputs are not usable. Withdraw them, and run Perch again.
  This includes the outputs of heads over version 1 embeddings.
- **Reference check:** `robin-parity-checks` at commit `79f3b38`,
  `results/2026-12-03-perch/`. The audio is the 14 SoundHub clips and 70 copies at
  44.1 kHz, 32 kHz, two channels, 24-bit, and 3 s, compared with `perch-hoplite` 1.0.2.
  The check ran on Robin `b048cb1` with this change uncommitted (the diff without this
  file has sha256 `6131b1d2d16a30237d6933de9f92961e1ae58adbf847667d2a9dba9c30001d52`).
  It passed on the default bounds: 469 full windows judged, 0 failures, a largest score
  difference of 7.8e-6, and a lowest cosine of 1.000000. Version 1 failed the same check.

## model:perch/v1p8 version 1

- **Date:** 2026-10-09
- **Commit:** 6378ee4
- **Cause:** the first version, when the table was added. The entry was named
  `model:perch/v8` until adf2b62 (2026-11-13), which renamed the model to say that it is
  Perch v1.8. The rename did not change the scores.
- **Outputs:** none before.
- **Old outputs:** none before. Outputs made before adf2b62 name `model:perch/v8`.

## head_runtime:onnx version 1

- **Date:** 2026-10-09
- **Commit:** 6378ee4
- **Cause:** the first version, when the table was added.
- **Outputs:** none before.
- **Old outputs:** none before.
