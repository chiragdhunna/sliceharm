"""Compress a real neural network and record who gets worse.

Trains a small network on the public Adult census data (UCI, CC BY 4.0), removes most of
its weights, rounds the rest to 4 bits, and stores for every test person whether each
model was right.

    uv run --with scikit-learn --with pandas python examples/compress_adult.py
"""

import copy
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

data = fetch_openml(data_id=1590, as_frame=True)
people, rich = data.data.drop(columns=["fnlwgt"]), (data.target == ">50K").to_numpy()
order = np.random.default_rng(0).permutation(len(people))
train, test = order[:24000], order[24000:]
x = pd.get_dummies(people, dtype=float)
scale = StandardScaler().fit(x.iloc[train])
x = np.clip(scale.transform(x), -5, 5)
full = MLPClassifier((128, 64), early_stopping=True, random_state=0, max_iter=60)
full.fit(x[train], rich[train])


def compress(model: MLPClassifier, keep: float, bits: int) -> MLPClassifier:
    """Magnitude pruning, then uniform rounding of each layer's weights."""
    small = copy.deepcopy(model)
    for w in small.coefs_:
        w[np.abs(w) < np.quantile(np.abs(w), 1 - keep)] = 0
        step = np.abs(w).max() / (2 ** (bits - 1) - 1)
        w[:] = np.round(w / step) * step
    return small


right = full.predict(x[test]) == rich[test]
print(f"full model: {right.mean():.4f}")
small_right = {}
for name, keep in (("light", 0.5), ("heavy", 0.2)):
    small_right[name] = compress(full, keep, 4).predict(x[test]) == rich[test]
    print(f"{name}, keeping {keep:.0%} at 4 bits: {small_right[name].mean():.4f}")
columns = [
    "age",
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "sex",
    "race",
    "hours-per-week",
]
table = people.iloc[test][columns].astype(object)
table = table.where(table.notna(), "unknown")
with Path("src/sliceharm/adult.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["full", *small_right, *columns])
    scores = zip(right, *small_right.values(), strict=True)
    for correct, row in zip(scores, table.itertuples(index=False), strict=True):
        writer.writerow([*map(int, correct), *row])
