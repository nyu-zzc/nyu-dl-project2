Round18 report and executed evidence notebook (CPU-only builder)

This directory contains lock-external reporting code. It does not modify the
training project, public repository, model weights or predictions. It does not
run training, model inference, test generation or packaging.

Readiness check, from any working directory:
  python /path/to/report/build_all.py

Only after the completed pipeline has all 18 stages, all six full validation
runs, completed GRPO300 and the recorded eligible selection:
  python /path/to/report/build_all.py --build --data-dir /path/to/official/data

The extractor reuses the SHA-pinned reviewed candidate gate, checks source and
artifact hashes, and recomputes all new development metrics from saved native
outputs with the supplied parser and labels. No expressions are evaluated.
Baseline values come from the existing own-run evidence inventory, not external
repository result claims. The selected adapter count is read from its saved
safetensors header. Missing or incomplete stages reject the final build.

Generated artifacts:
  report.pdf                         Seven pages, including references
  report_evidence.json               Actual, completed, hash-bound data
  executed_evidence.ipynb             Really executed CPU saved-evidence cells
  figures/reward_curves.{png,pdf,svg}  600 dpi raster and editable/vector formats
  figures/*source_data.csv           All plot source values
  rendered_pages/page-1.png ...       Every rendered page for visual review
  report_build.json                  Build receipt (pending visual review)

Inspect every rendered page and the figure before delivering. A build receipt
is not a visual-inspection PASS. Save a separate visual_review.json afterwards.

For rebuilding an extracted report source folder with existing verified data:
  python plot_report.py --evidence report_evidence.json --output figures
  python build_report.py --evidence report_evidence.json --metadata metadata.json --figures figures --output report.pdf
  python build_notebook.py --evidence report_evidence.json --output executed_evidence.ipynb

Dependencies for reporting: reportlab, matplotlib, PyMuPDF, nbformat, nbclient,
ipykernel, safetensors; exact training versions remain in the experiment
manifests. The notebook is beside report_evidence.json, so it executes portably
inside report_source/; its plot references figures/reward_curves.png. It never
claims to have executed the historical GPU training in notebook cells.

The new Kaggle result remains pending by default. An online score can only be
reported with an explicit user-provided observation recorded in metadata.json.
Development accuracy must not be substituted for Kaggle accuracy or filenames.
The public repository is referenced, not modified by this builder.
