# Houston Traffic Risk Analysis

An independent statistical and geospatial study of rear-end collisions across the Houston metropolitan region.

## Motivation

Following two rear-end collisions within a two-week period, I wanted to investigate where and when these collisions occur and whether their patterns could be better understood through historical transportation and weather data.

## Findings

- **1.73 million** crash records analyzed across ten years.
- **231** roadway corridors evaluated.
- **FM 1093 and FM 1960** exceeded twice the pooled exposure-adjusted rear-end crash rate.
- **Friday at 5 PM** was the highest-frequency rear-end crash period on eligible mainlane corridors.
- Widespread rainfall was associated with **9.8% higher hourly crash frequency** after temporal adjustment.
- Regional weather observations offered limited incremental predictive improvement beyond calendar patterns.

## Weekly crash patterns

![Weekly rear-end crash patterns](figures/exploratory/weekly_rear_end_patterns.png)

## Interactive map

[Houston Traffic Risk Explorer](results/maps/houston_traffic_explorer.html)

Download and open the HTML file in your browser to explore corridor-level crash rates, crash counts, traffic exposure, and credible intervals.

## Methodology

- Historical data acquisition and preparation
- Geospatial crash-to-roadway matching
- Traffic exposure reconciliation
- Exploratory statistical analysis
- Empirical Bayes estimation
- Poisson regression with clustered standard errors
- Gradient boosting with chronological holdout evaluation
- Interactive geographic visualization

## Data sources

- TxDOT Crash Records Information System (CRIS)
- TxDOT historical roadway inventories
- TxDOT historical AADT records
- NOAA historical weather observations
- Geographic boundary datasets

## Repository structure

- `scripts/`: Data acquisition and preparation
- `notebooks/`: Research and statistical analysis
- `figures/`: Research visualizations
- `results/maps/`: Interactive map and aggregated geographic data
- `results/summary/`: Research findings

Underlying crash records and intermediate datasets are excluded from version control.

## Research summary

[Read the full research summary and limitations](results/summary/research_summary.md).

## Tools

Python, pandas, NumPy, GeoPandas, PyArrow, SciPy, statsmodels, scikit-learn, Matplotlib, Seaborn, Leaflet, and MapLibre.

## Author

Jacob Kauffman

[Website](https://jacobmkauffman.com) | [GitHub](https://github.com/jmkauffman8)
