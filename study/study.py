"""Adapted from breast_cancer_classification.ipynb, with malignant as positive."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .metrics import evaluate


def split():
    x, y = load_breast_cancer(return_X_y=True)
    # Preserve the source split before reversing the positive class.
    train, test, yr, yt = train_test_split(x, y, test_size=.3, stratify=y, random_state=42)
    return train, test, 1-yr, 1-yt


def run():
    train, test, yr, yt = split()
    keep = (np.abs(train - train.mean(axis=0)) <= 3*train.std(axis=0, ddof=1)).all(axis=1)
    rows = []
    for name, classifier in [
        ('Logistic', LogisticRegression(random_state=42)),
        ('Trimmed logistic', LogisticRegression(random_state=42)),
        ('RBF SVM', SVC()),
        ('Random forest', RandomForestClassifier(random_state=42)),
    ]:
        mask = keep if name == 'Trimmed logistic' else np.ones(len(yr), dtype=bool)
        model = make_pipeline(StandardScaler(), classifier).fit(train[mask], yr[mask])
        if isinstance(classifier, SVC):
            scores, cutoff = model.decision_function(test), 0.
        else:
            scores, cutoff = model.predict_proba(test)[:, 1], .5
        rows.append(dict(model=name, **evaluate(yt, scores, cutoff), training_rows=int(mask.sum())))
    return rows
