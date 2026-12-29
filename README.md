# Density Boosts Zero-Shot Learning

Research code for strict zero-shot Android malware category classification on
CICMalDroid2020 count features. This release contains the V9 strict ZSL server
extension, the preserved legacy V9 source, training code, protocol documentation
and the original package's validation records.

## Scope

- Four malware categories, with benign samples excluded.
- All six two-seen/two-unseen partitions and seeds 42, 43, 44, 45, 46.
- Seen-only training and validation are used for preprocessing, training,
  checkpoint selection and scoring calibration. Unseen labels are used for
  evaluation after prediction.
- A dual-head MLP projects to fixed, manually specified semantic prototypes.
  The extension compares a student, an EMA teacher and a consistency-trained
  EMA teacher, together with matched augmentation controls.
- The historical semantic prototypes have not been independently validated.
  The evaluation is exploratory and uses previously inspected partitions.

The main strict ZSL prediction chooses between two unseen labels. Seen holdout
and unseen test results use separate candidate sets. The code does not
establish joint generalized ZSL performance or cross-dataset transfer.

## Requirements

The supplied setup targets Linux x86_64 and Python 3.10–3.12. GPU mode requires
a compatible NVIDIA driver. The setup installs pinned Python dependencies in
a local virtual environment. See `requirements-*.txt` and `setup.sh`.

```bash
bash setup.sh gpu
```

For a CPU environment, use `bash setup.sh cpu` and set
`V9_ALLOW_CPU=1` when launching. The GPU driver is managed separately.

## Dataset

Obtain the CICMalDroid2020 feature CSV from an authorized source. The dataset
is not distributed in this repository. The expected file contains 11,598 rows,
470 count features and a `Class` column. The loader checks the exact SHA-256
recorded in `legacy_v9.py`, so a differently encoded or modified CSV will be
rejected even if its values appear equivalent. See `METHOD.md` for details.

## Run

Use the launcher with the absolute path to the CSV:

```bash
bash run_server.sh /absolute/path/to/feature_vectors_syscallsbinders_frequency_5_Cat.csv
```

For a long server run, launch in the background and inspect the log:

```bash
nohup bash run_server.sh /absolute/path/to/data.csv > server_run.log 2>&1 &
tail -f server_run.log
```

The launcher creates a new directory under `runs/` and prints its path.
Resume an interrupted run with the same code, data and environment:

```bash
bash resume_server.sh /absolute/path/to/runs/V9_RUN /absolute/path/to/data.csv
```

Verification of a completed run requires its full output directory, including
weights:

```bash
bash verify_results.sh /absolute/path/to/runs/V9_RUN
```

The run writes `paper_summary.csv`, per-split and per-seed tables,
`paired_differences.csv`, `results.zip` and a completion marker after
verification. The full output directory is needed for resuming. A job that
was interrupted before completion starts again from its first epoch.

## Code map

| File | Role |
|---|---|
| `run_v9.py` | Fixed protocol, orchestration, aggregation and verification |
| `training.py` | Student and teacher training |
| `legacy_v9.py` | Preserved original V9 implementation used by the extension |
| `METHOD.md` | Method and comparison details |
| `PROVENANCE.md` | Source identity and release changes |
| `BUILD_VALIDATION.md` | Historical synthetic checks of the server package |
| `tests/` | Supplied numerical and integration checks |

The original server package's validation records cover synthetic tests.
The release changes the default CSV path and updates the bundle hashes.
Existing run contracts from the original package cannot be resumed with this
release. Start a fresh run for this release.

## Reproduction scope

This package covers the V9 strict ZSL extension. The manuscript also reports
a separate frozen-model count-erasure and semantic sensitivity analysis. The
corresponding sensitivity runner is not included here. Archive its exact source
and configuration with the paper release to reproduce those analyses. The
historical results should retain their original source and run identities.

## Citation and license

The manuscript citation and repository license can be added by the authors
once the publication details and code ownership are confirmed. Dataset access
and redistribution are governed by the dataset provider's terms.
