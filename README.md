# Datheon Machine Learning & Data Science Internship

This repository contains machine-learning projects completed as part of the
Datheon Machine Learning & Data Science Internship. The projects demonstrate
supervised classification and regression workflows, including preprocessing,
model evaluation, and visualizations.

## Projects

### Multi-Class Classification Benchmark: Iris

Compares Logistic Regression and Decision Tree classifiers on the Iris dataset.
The notebook covers exploratory analysis, train/test splitting, evaluation
metrics, confusion matrices, and decision-boundary visualizations.

- [Project README](./Multi-Class%20Benchmark%20Classification%20Pipeline%20%28Iris%20%20Wine%29/README.md)
- [Jupyter notebook](./Multi-Class%20Benchmark%20Classification%20Pipeline%20%28Iris%20%20Wine%29/iris_classification_benchmark.ipynb)

### California Housing Regression

Compares Ordinary Least Squares, Ridge, and Lasso regression models to predict
California house values. The workflow includes preprocessing, cross-validation
for regularization tuning, test-set metrics, and diagnostic plots.

- [Project README](./Real%20Estate%20Housing%20Price%20Prediction%20%28Ridge%20%26%20Lasso%20Regression%29/README.md)
- [Python script](./Real%20Estate%20Housing%20Price%20Prediction%20%28Ridge%20%26%20Lasso%20Regression%29/housing_regression.py)
- [Jupyter notebook](./Real%20Estate%20Housing%20Price%20Prediction%20%28Ridge%20%26%20Lasso%20Regression%29/California_Housing_Regression_Comparison.ipynb)

## Repository structure

```text
.
├── README.md
├── Multi-Class Benchmark Classification Pipeline (Iris  Wine)/
│   ├── README.md
│   └── iris_classification_benchmark.ipynb
└── Real Estate Housing Price Prediction (Ridge & Lasso Regression)/
    ├── README.md
    ├── California_Housing_Regression_Comparison.ipynb
    ├── housing_regression.py
    ├── requirements.txt
    └── outputs/
        ├── model metrics and diagnostic plots
        └── notebook-generated metrics and plots
```

## Getting started

Each project has its own instructions and dependencies in its README. For the
regression script, install its dependencies and run it from its project folder:

```bash
python -m pip install -r requirements.txt
python housing_regression.py
```

The Iris project is run as a Jupyter notebook. See its
[project README](./Multi-Class%20Benchmark%20Classification%20Pipeline%20%28Iris%20%20Wine%29/README.md)
for setup and execution instructions.
