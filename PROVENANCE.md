# Source provenance and changes

The local `legacy_v9.py` is an unchanged copy of the executed `DBZSL_V9_Final_Server_VERIFIED.py` recovered from the prior package. SHA-256:

`3d3972837daf6993bc1885c341bdb712ab09525b6c1be6900cf859d5fefed172`

This hash matches the source identity recorded in the supplied historical partial-run contract. The older similarly named `DBZSL_V9_Final_Experiment_SERVER.py` is not substituted.

The inspected historical archive `V9_Full_Run_02(1).zip` contained 229 evaluation records: 55 each for S01–S04 and 9 for S05; S06 was absent. Thus the prior run was incomplete. It was inspected read-only; none of those outputs is filled in, relabeled or reused as a result of the new extension.

New files implement a bounded extension:

- `training.py`: preserved baseline loss, network, SMOTE/density options and stopping recipe, with a passive EMA teacher and one optional semantic consistency loss. Compiled steps improve execution; model predictions are batched without `model.predict` threadpool creation.
- `run_v9.py`: fixed primary-only protocol, five seeds, matched comparisons, protected fresh-run contract, atomic job commits, checksummed resume and recomputed final verification.
- `tests/`: synthetic numerical/scope/failure tests.
- Shell launchers, pinned requirements, method specification and usage guide.

The old combined primary + benign-near-OOD suite is intentionally not executed: the user's latest scope is four malware categories and strict 2/2 ZSL. This package's 450 primary evaluations differ from the old primary suite's 330 because EMA-only and consistency comparisons are added. Six partitions × five seeds × (11 old + 4 added) = 450.

Baseline mathematical behavior is retained, but this is a fresh matched rerun. Updated dependencies, compiled steps and new teacher bookkeeping mean historical bitwise equality is not promised. The reproduced descriptors remain explicitly historical/unvalidated. The new comparison is EMA + consistency versus EMA alone, not a claim that EMA itself was invented here.

`bundle_hashes.json` covers all distributed static package files except itself. Run contracts store those hashes; every completed job is linked to its contract hash. A same-version, same-environment resume is required. No original audit file or historical output is an editable input or output of these launchers.

## GitHub release copy

The release copy replaces the server-specific default CSV path in
`run_v9.py`, `run_server.sh` and `resume_server.sh` with a generic path.
Pass the dataset path explicitly. The release README is written for public
use and the bundle manifest is regenerated for this copy. The legacy source
and model implementation are unchanged. The validation reports describe
checks on the original server package, before these release-only edits.
Existing run contracts refer to the original bundle and cannot be resumed
with this copy.
