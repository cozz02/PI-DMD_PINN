# Presentation Comparison: Data Loss vs Pi-DMD

This version uses Pi-DMD labels and linear/bounded presentation scales to avoid over-emphasizing separation in the plot.

## Main Reading

- Best overall by worst max absolute error: **data loss** (0.2248).
- Best Pi-DMD variant: **Pi-DMD r=10** (2.2731).
- The full data-loss run uses all cloud-low snapshots, so it is a supervised upper-reference rather than a sparse-data baseline.

## Summary

| variant | worst max abs | mean rel L2 | final rel L2 | data loss ratio |
|---|---:|---:|---:|---:|
| data loss | 0.224759 | 0.032314 | 0.034361 | 0.000118 |
| Pi-DMD r=5 | 2.430235 | 0.329016 | 0.492797 | 0.398642 |
| Pi-DMD r=7 | 2.423040 | 0.334383 | 0.505289 | 0.274299 |
| Pi-DMD r=10 | 2.273144 | 0.314998 | 0.468291 | 0.233618 |

## Figures

- `comparison_plots\pidmd_balanced_accuracy_comparison.png`
- `comparison_plots\pidmd_rank_accuracy_zoom.png`
