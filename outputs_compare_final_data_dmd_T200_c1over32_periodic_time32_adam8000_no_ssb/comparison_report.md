# Final Advection Comparison

Variants: `data loss`, `Pi-DMD r=5`, `Pi-DMD r=7`, `Pi-DMD r=10`.
The comparison plots use linear presentation scales for accuracy metrics and Pi-DMD labels throughout.

| rank | variant | worst max abs | worst time | worst rel L2 | final rel L2 | elapsed s | loss ratio |
|---:|---|---:|---:|---:|---:|---:|---:|
|  | data loss | 2.247586e-01 | 180.2 | 4.618325e-02 | 3.436054e-02 | 1748.08 | 1.179569e-04 |
| 5 | Pi-DMD r=5 | 2.430235e+00 | 50.5 | 6.215544e-01 | 4.927967e-01 | 1327.10 | 3.986424e-01 |
| 7 | Pi-DMD r=7 | 2.423040e+00 | 50.5 | 6.434969e-01 | 5.052889e-01 | 1666.74 | 2.742993e-01 |
| 10 | Pi-DMD r=10 | 2.273144e+00 | 180.2 | 5.956309e-01 | 4.682915e-01 | 3274.23 | 2.336181e-01 |

Best overall: `data loss`. Best Pi-DMD variant: `Pi-DMD r=10`.

Presentation figures:
- `comparison_plots/pidmd_balanced_accuracy_comparison.png`
- `comparison_plots/pidmd_rank_accuracy_zoom.png`
