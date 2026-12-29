# Build validation — 25 November 2026

**Status: PASS for the executed software checks below.** These checks are synthetic CPU tests, not real dataset results or proof of scientific novelty.

| Check | Observed result |
|---|---|
| Core numerical, scope and preservation tests | 18 passed |
| Short end-to-end integration | 5 neural fits; 15 primary evaluations; all paths completed |
| Completed-job resume | All 6 completed job groups reused; contents and modification times unchanged |
| Deliberate failure scenarios | 6 rejected with nonzero status; corrupt or incomplete runs did not retain success |
| Complete synthetic coverage | All 6 class splits × 5 seeds × 15 evaluations = 450 primary evaluations |
| Full coverage accounting | 150 neural fits; 180 committed job groups; 900 primary/sensitivity metric records |
| Saved weight files | 210 present and checksummed |
| Final metric verification | Every prediction, metric, per-class table and confusion matrix recomputed |
| Aggregation | Every method/scorer's seed-level macro-recall mean and sample SD independently checked |
| 470-feature network | Forward/backward finite-gradient test passed |
| Actual SMOTE oversampling | Imbalanced test generated synthetic training rows; density fitting used original training rows |
| Closely spaced scores | Adjacent floating-point scores retained their ordering after CSV serialization |
| Dependency consistency | pip check passed in the execution environment |
| Python 3.10 installer resolution | Binary-wheel dry-run resolved successfully; not a Python 3.10 execution test |
| Shell launchers | Syntax passed; paths with spaces and missing-input error propagation passed |
| Protected originals | All four audit hashes unchanged; original V9 result archive hash unchanged |

Execution environment: Linux x86_64, Python 3.12.14, TensorFlow CPU 2.18.1, Keras 3.8.0, NumPy 2.0.2, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, imbalanced-learn 0.13.0.

The short integration used two epochs. The full 450-evaluation coverage test used one epoch per neural fit on 120 synthetic rows with 12 features. The separate dimension test exercised 470 input features. No synthetic metric is a malware accuracy estimate. After an adjacent-float CSV verification correction, all 450 saved evaluations were recomputed again using the release verifier; the numerical training implementation was unchanged. The correction also has its own passing regression test.

The full audited CSV was not available in this build environment. Its required SHA-256, schema and counts are enforced by the server entry point, based on the recovered original V9 configuration. No real GPU execution, actual full-data experiment, server runtime estimate, accuracy gain or 65% result was established here. The GPU installer and real-run launcher check the actual server device before training.

`validation/` contains the test records and source/environment identities. No existing V9 output or protected audit file was edited. No missing 139-feature file was searched for.
