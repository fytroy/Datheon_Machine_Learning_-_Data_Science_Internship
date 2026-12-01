"""Compare linear regression models on the California Housing dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/"
    "datasets/housing/housing.csv"
)
TARGET = "median_house_value"
RANDOM_STATE = 42
ALPHAS = np.logspace(-3, 1, 9)


def load_data(data_source: str) -> pd.DataFrame:
    """Load a local CSV or URL and check that it contains the target."""
    data = pd.read_csv(data_source)
    if TARGET not in data.columns:
        raise ValueError(f"Dataset must contain the target column {TARGET!r}.")

    data = data.dropna(subset=[TARGET]).copy()
    if data.empty:
        raise ValueError("Dataset contains no rows with a target value.")
    return data


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Impute and scale numeric columns, encode categories, and add interactions."""
    numeric_features = features.select_dtypes(include="number").columns.tolist()
    categorical_features = features.select_dtypes(exclude="number").columns.tolist()
    if not numeric_features and not categorical_features:
        raise ValueError("Dataset must contain at least one feature column.")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "interactions",
                PolynomialFeatures(
                    degree=2,
                    interaction_only=True,
                    include_bias=False,
                ),
            ),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )
    return ColumnTransformer(transformers=transformers)


def make_pipeline(
    preprocessor: ColumnTransformer, estimator: BaseEstimator
) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def plot_correlation(data: pd.DataFrame, output_path: Path) -> None:
    numeric_data = data.select_dtypes(include="number")
    correlation = numeric_data.corr()
    figure_size = max(8, len(correlation.columns) * 0.8)
    fig, ax = plt.subplots(figsize=(figure_size, figure_size * 0.75))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation.columns)
    ax.set_title("Training-set numeric feature correlations")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_diagnostics(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, len(predictions), figsize=(16, 5), sharey=True)
    if len(predictions) == 1:
        axes = [axes]
    target_values = y_test.to_numpy()
    lower = min(target_values.min(), *(values.min() for values in predictions.values()))
    upper = max(target_values.max(), *(values.max() for values in predictions.values()))

    for ax, (name, predicted) in zip(axes, predictions.items()):
        ax.scatter(target_values, predicted, alpha=0.25, s=12)
        ax.plot([lower, upper], [lower, upper], color="red", linestyle="--")
        ax.set_title(name)
        ax.set_xlabel("Actual value")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Predicted value")
    fig.suptitle("Predicted vs. actual house values")
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, predicted in predictions.items():
        residuals = target_values - predicted
        x_values = np.linspace(residuals.min(), residuals.max(), 400)
        density = gaussian_kde(residuals)
        ax.plot(x_values, density(x_values), label=name)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_title("Test-set residual distributions")
    ax.set_xlabel("Residual (actual - predicted)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "residual_distributions.png", dpi=150)
    plt.close(fig)


def run_experiment(
    data: pd.DataFrame,
    output_dir: Path,
    cv_folds: int = 5,
    n_jobs: int = -1,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = data.drop(columns=[TARGET])
    target = data[TARGET]
    if features.empty:
        raise ValueError("Dataset must contain at least one feature column.")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    plot_correlation(
        pd.concat([X_train, y_train.rename(TARGET)], axis=1),
        output_dir / "correlation_heatmap.png",
    )

    preprocessor = build_preprocessor(X_train)
    candidates = {
        "OLS": TransformedTargetRegressor(
            regressor=make_pipeline(preprocessor, LinearRegression()),
            transformer=StandardScaler(),
        ),
        "Ridge": TransformedTargetRegressor(
            regressor=make_pipeline(preprocessor, Ridge()),
            transformer=StandardScaler(),
        ),
        "Lasso": TransformedTargetRegressor(
            regressor=make_pipeline(
                preprocessor,
                Lasso(
                    max_iter=10_000,
                    tol=1e-3,
                    selection="random",
                    random_state=RANDOM_STATE,
                ),
            ),
            transformer=StandardScaler(),
        ),
    }

    predictions: dict[str, np.ndarray] = {}
    rows = []
    for name, model in candidates.items():
        print(f"Fitting {name}...")
        if name in {"Ridge", "Lasso"}:
            search = GridSearchCV(
                estimator=model,
                param_grid={"regressor__model__alpha": ALPHAS},
                scoring="neg_root_mean_squared_error",
                cv=cv_folds,
                n_jobs=n_jobs,
                refit=True,
            )
            search.fit(X_train, y_train)
            fitted_model = search.best_estimator_
            best_alpha = float(search.best_params_["regressor__model__alpha"])
        else:
            fitted_model = model.fit(X_train, y_train)
            best_alpha = np.nan

        predicted = fitted_model.predict(X_test)
        predictions[name] = predicted
        rows.append(
            {
                "model": name,
                "alpha": best_alpha,
                "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                "mae": float(mean_absolute_error(y_test, predicted)),
                "r2": float(r2_score(y_test, predicted)),
            }
        )

    results = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    results.to_csv(output_dir / "model_metrics.csv", index=False)
    plot_diagnostics(y_test, predictions, output_dir)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare OLS, Ridge, and Lasso on California housing data."
    )
    parser.add_argument(
        "--data",
        default=DATA_URL,
        help="Path to a housing CSV or a CSV URL (defaults to the supplied dataset).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for metrics and diagnostic plots.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds for Ridge and Lasso tuning.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for GridSearchCV; use 1 to run serially.",
    )
    args = parser.parse_args()
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2.")

    data = load_data(args.data)
    results = run_experiment(
        data,
        output_dir=args.output_dir,
        cv_folds=args.cv_folds,
        n_jobs=args.n_jobs,
    )
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest test RMSE: {results.iloc[0]['model']}")
    print(f"Outputs saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
