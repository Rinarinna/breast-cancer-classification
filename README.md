# Breast cancer classification

**Source-based adaptation.** Derived from [breast_cancer_classification.ipynb](https://github.com/Rinarinna/codes/blob/67ccd0b6ed0e8fe78fd72b03b7b93121fe882c50/breast_cancer_classification.ipynb). The local notebook matched the GitHub blob. All results below come from a fresh run of this refactor.

Source notebook SHA-256 `9b0580c3ae8ff1c484f0adf45a67125e9a5dd1fd392fdaf77bddf879c9a95b9c`.

## Study design

How does training-set outlier removal affect errors on the same held-out observations?

Use the public [Wisconsin Diagnostic Breast Cancer dataset](https://doi.org/10.24432/C5DW2B) by Wolberg, Mangasarian, Street and Street, packaged in scikit-learn. The loader supplies 569 rows and 30 numeric features. Reproduce the original stratified 70/30 split (seed 42), then encode malignant as 1. No patient identifiers are exported.

Fit scaling inside each training pipeline. Compare logistic regression with and without removing training observations beyond three standard deviations on any feature, RBF SVM and random forest. The SVM uses a zero margin cutoff. Other models use 0.5. Unlike the exploratory notebook, trimming leaves every test case in place.

Trimming removed 54 training rows. False positives fell from one to zero while missed malignant cases rose from one to two. A small single holdout cannot establish superiority. Educational benchmark only, with no external clinical validation or diagnostic use.

## Reproduce locally

Use Python 3.13 from the repository root. The following commands target macOS and Linux. On Windows activate with `.venv\Scripts\activate`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m study
python -m unittest discover -s tests -v
```

The analysis runs offline after installation. GitHub Actions repeats the run and compares report files within the same environment. Floating-point details can vary across platforms.

## Recorded run

| model | auc | recall | precision | fp | fn |
|---|---|---|---|---|---|
| Logistic | 0.998102 | 0.984375 | 0.984375 | 1 | 1 |
| Trimmed logistic | 0.99854 | 0.96875 | 1.0 | 0 | 2 |
| RBF SVM | 0.99781 | 0.96875 | 0.96875 | 2 | 2 |
| Random forest | 0.991311 | 0.90625 | 0.920635 | 5 | 6 |

AUC denotes ROC area. AP is average precision. Gini equals twice AUC minus one. FP and FN count false positives and false negatives.

![Malignant recall on the common test set](reports/comparison.svg)

[Full CSV](reports/summary.csv) · [JSON](reports/metrics.json) · [Analysis notebook](notebooks/analysis.ipynb) · [Implementation](study/study.py)

The notebook uses the same environment in an optional Jupyter frontend. Run all cells in order. The CLI regenerates all three report files. README values are a snapshot.
