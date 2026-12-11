# Predicting antibody binding with fewer measurements

This repository accompanies the MIT 6.3930 project report by Linjian Ni and Samantha Shih. The project compared a curve-based sequence model, Binding Curve Net (BCN), with a direct affinity network (DAN) on archived antibody measurements. The goal was to understand how the number and choice of training concentrations affect which variants a model recommends for follow-up.

## Run the reproducibility check

From the repository root, with Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The check uses saved out-of-fold predictions and requires no GPU. It verifies input checksums and recomputes shortlist counts, affinity ranks and errors, and paired intervals for the included 4-4-20 analyses. The replay's brightness scores are recomputed from archived per-variant cross-entropy losses. See [methods and artifact layout](METHODS.md) for details.

| Analysis | What the bundle reproduces |
| --- | --- |
| Shared three-concentration panels | The original randomized-panel Spearman contrast and the later first-pick counts from the same predictions. |
| Matched concentration budget | Model scores at 1, 3, 5, 7 and 10 concentrations, by schedule and averaged across schedules, plus paired contrasts. |
| Sequential concentration replay | Scores at each stage for the adaptive policy, fixed spacing and five random paths, alongside the registered three-reading decision. |

This is an evaluation release. The command re-scores the archived outputs. Replicating model training and evaluating the additional assays are outside the runnable bundle.

The primary assay comes from [Adams et al., eLife (2016)](https://doi.org/10.7554/eLife.23156). The authors provide the [original Tite-Seq data and analysis](https://github.com/jbkinney/16_titeseq). The records here contain numerical evaluation inputs and ordered integer identifiers used for tie-breaking.
