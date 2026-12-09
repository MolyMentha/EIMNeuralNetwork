# Checks performed during repository preparation

The release preparation did **not** rerun every historical full-budget PDE
experiment. It performed the following checks in the organized checkout:

1. `python -m pytest`: **2 algorithm tests passed**. These test the
   exponential counterexample repair and the cardinal-entry bound for a
   random complex evaluation matrix.
2. `python scripts/run_stabilized_eim_core_experiments.py --quick --output-dir results/github_smoke`:
   completed the reduced core interpolation/noise/grid experiment.
   Scratch results are ignored by Git.
3. `python scripts/audit_poisson10d_linear_stage.py --archive results/poisson10d_linear_stage/fixed`:
   returned `complete_verified=true`. It checked 30 randomized paths,
   2 fixed paths, 7,200 stages, 120 full CPU candidate rescorings and
   1,024 full-H1 identities. Independently recomputed endpoint metrics
   differed by at most 5.45e-15 in absolute value.
4. `python -m compileall -q scripts tests supplementary results`: passed
   syntax compilation. This is not an import/dependency or numerical test.
5. `python tools/release_inventory.py`: checks for accidental private/local
   state, selected credential patterns, files over 50 MiB and missing figure
   dependencies; writes the release inventory. It is a guardrail, not a
   guarantee that every possible secret pattern has been detected.

The fresh audit is saved as `poisson10d_release_audit.json` beside this file.
Its fixed-baseline archive is the included copy, not a distinct independent
rerun directory, and the audit records that limitation explicitly.
Historical audit files under `results/` are preserved from the source project.

The checked environment was Windows, Python 3.14.5, NumPy 2.4.4 and SciPy
1.17.1. Other platform/version combinations have not been exhaustively tested.
No new software/data license or acceptance/publication status is implied.
