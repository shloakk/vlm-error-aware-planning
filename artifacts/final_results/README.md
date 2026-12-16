# Final verified result manifest

These small files map the paper's reported numbers to the completed HPC runs.
They intentionally exclude large prediction pickles, checkpoints, datasets,
and private filesystem paths.

- `aggregate_metrics.csv`: exact C0-C3 open-loop metrics.
- `paired_bootstrap_c3_vs_c2.csv`: paired scene-level bootstrap analysis of
  per-sample mean L2, where delta is C3 minus C2 and negative favors C3.
- `action_error_groups.csv`: mutually exclusive Senna validation action groups
  among the 5,119 planning-valid samples.
- `run_manifest.csv`: scheduler jobs and the provenance fields available in the
  shared summaries. Blank cells mean the field must be recovered from the
  retained per-run metadata rather than guessed.

The validation cache contains 6,019 unique tokens. The planning metric code
uses VAD's future-valid flag, leaving 5,119 valid samples. The complete
training cache and aligned annotation contain 23,930 unique tokens.
