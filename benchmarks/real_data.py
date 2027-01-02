"""Measure leaks on five public datasets.

Each dataset has one model, metric and seed, chosen before seeing any result. Every row is printed.
Four datasets are downloaded (about 5 MB in total). Run all of them, or name some:

    python benchmarks/real_data.py
    python benchmarks/real_data.py breast_cancer voices
"""
import sys

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from leakgap import measure

UCI = "https://archive.ics.uci.edu/static/public/{}/data.csv"


def breast_cancer():
    """569 tumors, one row each. Ships with scikit-learn."""
    X, y = load_breast_cancer(return_X_y=True)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return dict(model=model, X=X, y=y, scoring="roc_auc")


def voices():
    """Parkinson's disease from voice recordings, about 6 per person. doi:10.24432/C59C74"""
    data = pd.read_csv(UCI.format(174))
    person = data["name"].str.rsplit("_", n=1).str[0]  # phon_R01_S01_1 is recording 1 of person S01
    model = make_pipeline(StandardScaler(), RandomForestClassifier(random_state=0))
    return dict(model=model, X=data.drop(columns=["name", "status"]), y=data["status"],
                scoring="roc_auc", groups=person)


def bikes():
    """Hourly bike rentals over two years. doi:10.24432/C5W894"""
    data = pd.read_csv(UCI.format(275))
    time = pd.to_datetime(data["dteday"]) + pd.to_timedelta(data["hr"], unit="h")
    # casual + registered is the target itself
    X = data.drop(columns=["instant", "dteday", "cnt", "casual", "registered"], errors="ignore")
    return dict(model=RandomForestRegressor(random_state=0, n_jobs=-1), X=X, y=data["cnt"],
                scoring="r2", time=time)


def housing():
    """California house prices by district. Districts within 20 km count as neighbors."""
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)
    km = 111.2 * np.column_stack([
        X["Latitude"], X["Longitude"] * np.cos(np.radians(X["Latitude"].mean()))])
    return dict(model=RandomForestRegressor(random_state=0, n_jobs=-1), X=X, y=y,
                scoring="r2", coords=km, radius=20)


def leukemia():
    """Two leukemia types from 7,129 gene measurements in 72 patients. doi:10.1126/science.286.5439.531"""
    X, y = fetch_openml(data_id=1104, as_frame=False, return_X_y=True)
    model = make_pipeline(StandardScaler(), SelectKBest(k=20), LogisticRegression(max_iter=1000))
    return dict(model=model, X=X, y=y, scoring="accuracy")


if __name__ == "__main__":
    datasets = [breast_cancer, voices, bikes, housing, leukemia]
    for load in datasets:
        if len(sys.argv) == 1 or load.__name__ in sys.argv[1:]:
            print(f"\n{load.__name__}: {load.__doc__}")
            print(measure(**load(), random_state=0))
