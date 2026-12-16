# Recorded Colab evidence

These are figures embedded in the final executed HTML report (the December 16 final rerun). The PNG files were extracted unchanged, not redrawn. The manifest maps each figure to the original notebook's execution number and output position and records its SHA-256 hash.

The three CSV files are complete displayed HTML tables, retaining the precision shown in the report. They are **not** the original full-precision CSV exports. Other results (including calibration, resources, robustness, Spark scaling, and hypothesis verdicts) appear as the archived original figures and in the full report under `reports/`.

The source CSV, full per-request prediction files, fitted model weights and original runtime's full results directory were not supplied here. To generate them, run the experiment locally; it writes to `warehouse_review_results/local_run/`. Never overwrite the archive with new results. Local measurements may differ due to hardware, dependency versions, and random numerical variation.
