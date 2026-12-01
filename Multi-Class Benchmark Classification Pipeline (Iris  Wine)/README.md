# Multi-Class Classification Benchmark: Iris

This project compares two supervised machine-learning classifiers on the Iris flower dataset:

- Logistic Regression
- Decision Tree

The complete workflow is in [iris_classification_benchmark.ipynb](./iris_classification_benchmark.ipynb). It includes exploratory data analysis, an 80/20 train/test split, feature scaling, evaluation metrics, confusion-matrix heatmaps, and two-feature decision-boundary visualizations.

## Project contents

```text
.
├── README.md
└── iris_classification_benchmark.ipynb
```

The notebook contains executed outputs, including metric reports and plots. The dataset is read from the Seaborn data repository when the notebook runs; it is not stored separately in this project.

## Requirements

- Python 3.9 or later
- Jupyter Notebook or JupyterLab, or Visual Studio Code with the Jupyter extension
- Internet access to download the dataset

The notebook uses:

- pandas
- NumPy
- scikit-learn
- Seaborn
- Matplotlib

Install the libraries and Jupyter with:

```bash
python -m pip install pandas numpy scikit-learn seaborn matplotlib jupyter
```

## Run the notebook

1. Open a terminal in the project directory.
2. Start Jupyter:

   ```bash
   jupyter notebook
   ```

3. Open `iris_classification_benchmark.ipynb` in the browser, or open it in VS Code with the Jupyter extension enabled.
4. Select a Python kernel with the required packages installed.
5. Run all cells from top to bottom.

The notebook loads the CSV from:

```text
https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv
```

## Workflow

1. Load and inspect the Iris CSV with pandas. The four measurements are input features and `species` is the target.
2. Explore measurement relationships with a Seaborn pairplot.
3. Split the data into 80% training and 20% test sets using stratification to preserve class proportions. `random_state=42` makes the split reproducible.
4. Train Logistic Regression and Decision Tree pipelines. Each pipeline applies `StandardScaler`; because scaling is inside the pipeline, it is fitted on training data only.
5. Compare accuracy, weighted precision, weighted recall, weighted F1-score, and per-class classification reports on the held-out test set.
6. Plot confusion-matrix heatmaps for both classifiers.
7. Visualize decision boundaries using petal length and petal width. These plots use separate two-feature models; the benchmark metrics are from the models trained on all four features.

## Results

With the notebook's fixed split and model settings, both models achieved the following scores on the 30-row test set:

| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

These are results for this particular train/test split, not a cross-validation estimate. The notebook's classification reports show per-species metrics, and its heatmaps show the counts of correct and incorrect predictions for each class.
