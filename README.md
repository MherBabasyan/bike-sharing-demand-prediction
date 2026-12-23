# Bike sharing demand prediction

How accurately can we estimate hourly Capital Bikeshare rentals in Washington, DC from calendar and weather data?

**Histogram gradient boosting** averaged 41.4 rentals of absolute error per hour. Its RMSE was 9.2% lower than the random forest's on the final quarter of 2012.

![Observed and estimated rentals by hour](hourly-demand.png)

## Evaluation

The first 21 months form the training set. The test set covers October through December 2012. Each of the 17,379 recorded hours belongs to one split. Missing hours are not imputed. The loader verifies that casual and registered rentals sum to the target and excludes both columns.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Histogram boosting | 65.411 | 41.367 | 0.895 |
| Random forest | 72.011 | 46.670 | 0.872 |
| Gradient boosting | 72.389 | 45.958 | 0.871 |
| Linear regression | 169.218 | 128.748 | 0.295 |
| Training mean | 204.428 | 156.868 | -0.028 |

The linear baseline uses numeric calendar fields. Trees can model separate commuting peaks on working days without manually specifying interactions. The chart averages across dates, so the [analysis notebook](analysis.ipynb) also checks which hours have the largest absolute errors.

These results describe one quarter with observed weather. The earlier coursework explored random splits across the full dataset, so this retrospective comparison is exploratory. For deployment, evaluate multiple rolling windows with weather forecasts available at prediction time and reserve fresh data for final testing.

## Reproduce

Tested with Python 3.13 on Windows. Run from the repository root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe benchmark.py
```

This regenerates [scores.csv](scores.csv) and the chart. To explore the manual residual fitting and AdaBoost voting implementations, open [analysis.ipynb](analysis.ipynb) in VS Code with the Jupyter extension and select the same environment. The AdaBoost example uses synthetic data for classification.

## Credits

Based on ACA ML Engineer Practice 21, Boosting. The chronological benchmark and analysis extend the course exercise.

Hadi Fanaee-T, [Bike Sharing Dataset](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The included course CSV adapts the hourly file with renamed fields, a removed record ID and rescaled weather variables.
