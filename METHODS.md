# Methods and files

This release checks the evaluation of published 4-4-20 assay measurements. There are five held-out groups with 974 variants eligible for affinity scoring. A first-pick hit is a variant in the strongest-binding tenth of its held-out group. Each model selects 20 variants per group. Lower predicted log affinity constants indicate tighter binding.

- The shared three-reading comparison includes the original all-variant ranking endpoint and a later descriptive score for the first 100 picks. The original ranking interval pools held-out variants for resampling.
- The matched budget comparison uses five budgets, two fixed reading schedules, and identical measurements across models within each schedule and budget. The paired resampling stays within held-out groups.
- The sequential replay records the performance of each policy on historical observations. Reading choices were based on information available up to each step. The first-pick outcome at three readings was the primary endpoint.

The first-pick evaluation ranks the mean of five model predictions. Published uncertainty intervals use shared paired resamples within an analysis and describe performance for the fitted models and evaluated panels.

## Data files

| Item | Contents |
| --- | --- |
| data/design.json | Fold sizes, seeds, schedule and policy names, condition identifiers, and evaluation thresholds. |
| data/expected.json | Reference metrics from the verified experiments. |
| data/fold_0.npz through data/fold_4.npz | Held-out predictions, observed affinity references, and summary losses. |
| data/SHA256SUMS | SHA-256 checksums checked before scoring. |

The NPZ arrays have the following axis order.

| Array | Axes or contents |
| --- | --- |
| ids, reference | Integer tie-order identifiers and fitted affinity references. |
| matched_three | Panel slot, seed, model, variant. Slot 0 is development-selected. Slots 1 through 5 are the shared random panels. |
| budget | Schedule, budget, model, seed, variant. |
| replay | Policy, budget, seed, variant. |
| replay_loss | Policy, budget, variant. Each value is an archived mean loss across usable held-out brightness readings. |

The report's additional assay descriptions cite [Vora and Araki et al.](https://doi.org/10.1016/j.cell.2026.05.013) and [Keith et al.](https://doi.org/10.1101/2025.03.28.645945).
