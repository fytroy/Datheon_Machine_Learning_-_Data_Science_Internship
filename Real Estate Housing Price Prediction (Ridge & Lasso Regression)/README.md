# California Housing Regression

Compare Ordinary Least Squares (OLS), Ridge, and Lasso regression models for
predicting `median_house_value` from the California Housing dataset.

The workflow:

- imputes missing numeric and categorical feature values inside a train-only
  preprocessing pipeline;
- standardizes numeric features, one-hot encodes categorical features, and
  generates pairwise numeric interactions;
- tunes Ridge and Lasso regularization strengths with cross-validation;
- standardizes the target within each training fold to keep regularized model
  fitting numerically stable, then converts predictions back to house-value
  units;
- evaluates every model on the same held-out test set using RMSE, MAE, and R²;
- saves a training-set correlation heatmap, predicted-vs-actual plots, residual
  density curves, and a metrics CSV.

Ridge and Lasso regularization help mitigate multicollinearity among the
engineered features. The correlation heatmap is included as a diagnostic; it
does not remove correlated features.

## Run

```powershell
python -m pip install -r requirements.txt
python housing_regression.py
```

By default, the script reads the supplied dataset URL and writes files to
`outputs\`. To use a downloaded CSV or change the output directory:

```powershell
python housing_regression.py --data housing.csv --output-dir results
```

Use `--cv-folds` to change the number of tuning folds and `--n-jobs 1` to run
GridSearchCV serially.
