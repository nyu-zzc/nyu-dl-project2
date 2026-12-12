REPORT SOURCE BUNDLE

This six-page English report is rebuilt from saved experiment evidence. It does
not run a model, generate predictions, or modify historical experiment files.

Local layout:
  report_evidence.json             Collected run metrics, all 448 rollout rows,
                                  native examples and source SHA-256 ledger.
  metadata.json                    Author and independently verified public URL.
  reward_source_data.csv           Complete training-curve source table.
  figure_contract.json             Predeclared figure design/aggregation limits.
  extract_report_evidence.py       Separate read-only historical extractor.
  plot_report.py                   Python-only quantitative plotting.
  build_report.py                  Portable ReportLab builder.
  figures/reward_curves.{png,pdf,svg}
  report.pdf                      Six-page report.
  renderedpages/page-{1..6}.png     Actual Poppler page renders.

Rebuild from this directory:
  python plot_report.py --evidence report_evidence.json --output figures
  python build_report.py --evidence report_evidence.json --metadata metadata.json --figures figures --output report.pdf

Equivalent canonical repository layout:
  python report_source/builder/plot_report.py --evidence report_source/evidence/report_evidence.json --output report_source/figures
  python report_source/builder/build_report.py --evidence report_source/evidence/report_evidence.json --metadata report_source/evidence/metadata.json --figures report_source/figures --output report.pdf

Rendering/QA after every PDF rebuild:
  pdftoppm -png -r 105 report.pdf renderedpages/page
  Inspect every page at readable size. Automatic bounds checks alone are not
  evidence that all tables, native-output boxes and citations are readable.

Dependencies for reporting: reportlab, matplotlib, numpy; Poppler for rendering.
The quantitative figure includes every arm and every scheduled checkpoint.
Non-overlapping means of four training updates are explicitly disclosed.
The figure exports editable PDF/SVG and a 600-dpi PNG for the notebook.

The public repository has been created and connector-verified:
  https://github.com/nyu-zzc/nyu-dl-project2
Repository ID: 1493668784; owner: nyu-zzc; visibility: public.
The metadata and first-page link now use this verified address.

All final scores are development validation, never an asserted Kaggle score.
The SFT-only stage began from an already GRPO-trained adapter. Final GRPO retains
the SFT56 score; it does not improve over SFT56 on the reused validation set.
