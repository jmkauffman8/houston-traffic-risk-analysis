# Houston Traffic Risk Analysis

## Overview

This study examines rear-end collision patterns across the Houston metropolitan region using historical crash records, roadway inventories, traffic exposure estimates, and weather observations.

## Analytical scope

- 1,731,144 reported crashes from 2016–2025
- 289,664 rear-end collisions
- 231 roadway corridors
- 421,887 assigned mainlane crashes in the primary analytical cohort
- 70,128 hourly observations from 2017–2024

## Key findings

### Traffic exposure and corridor risk

A Gamma-Poisson empirical Bayes model estimated rear-end crash rates per 100 million vehicle miles traveled (VMT).

| Corridor | Estimated rate | 95% credible interval |
|---|---:|---:|
| FM 1093 | 96.84 | 92.96–100.81 |
| FM 1960 | 91.43 | 88.71–94.20 |
| FM 529 | 74.52 | 70.20–78.96 |
| I-610 | 65.16 | 64.01–66.32 |
| SH 6 | 65.00 | 63.21–66.82 |

The pooled network rate was 42.70. FM 1093 and FM 1960 exceeded twice this benchmark.

Excluding 2017–2018 produced a Spearman rank correlation of 0.988, with all five leading corridors retained. The overlapping study periods make this a sensitivity check rather than independent validation.

### Temporal patterns

Friday from 5–6 PM recorded the highest average rear-end crash frequency, at 5.10 crashes per clock hour across eligible mainlane corridors.

### Weather associations

Poisson regression controlled for hour of the week, month, and year, using week-clustered robust standard errors.

Widespread rainfall was associated with 9.8% higher hourly rear-end crash frequency after adjustment, compared with 22.6% before adjustment. The adjusted 95% confidence interval was 3.1% to 16.9% higher frequency.

### Predictive modeling

Models were trained on 2017–2023 observations and evaluated on 2024 observations.

| Model | MAE | Poisson deviance |
|---|---:|---:|
| Historical baseline | 1.0302 | 1.2259 |
| Calendar model | 1.0190 | 1.2048 |
| Calendar and weather | 1.0162 | 1.2069 |

The calendar model achieved the lowest Poisson deviance. Regional weather observations provided limited incremental predictive improvement.

The highest predicted calendar-model quintile experienced approximately 13.4 times the hourly crash frequency of the lowest quintile.

### Interactive mapping

The interactive corridor explorer visualizes estimated crash rates, assigned crash counts, traffic exposure, and credible intervals using 2024 roadway geometries and pooled estimates from eligible years within 2017–2024.

## Limitations

Spatial matching is incomplete, coverage varies across years, and actual hourly traffic volume is unavailable. Weather associations are observational rather than causal. The 2025 weather dataset is incomplete, and corresponding annual traffic exposure estimates are unavailable.

The 2024 observations were held out from predictive model fitting but were included in earlier exploratory analyses.

Corridor-wide rates do not represent individual collision probabilities or segment-specific risk. Model-based uncertainty intervals do not capture all sources of systematic error.

## Conclusion

Traffic exposure adjustment meaningfully changes corridor comparisons, while temporal adjustment substantially reduces the apparent association between rainfall and rear-end crash frequency.

The study demonstrates the importance of geographic reconciliation, denominator selection, uncertainty quantification, and chronological predictive evaluation.
