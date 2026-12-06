# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.
    """
    repo_root = Path(__file__).resolve().parents[1]
    candidates = (
        [Path(path)]
        if path is not None
        else [
            repo_root / "student-mat-mini.csv",
            repo_root / "datasets" / "student-mat-mini.csv",
            repo_root / "datasets" / "student-mat.csv",
            repo_root / "student-mat.csv",
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            with candidate.open("r", encoding="utf-8") as handle:
                header = handle.readline()
            separator = ";" if header.count(";") > header.count(",") else ","
            return pd.read_csv(candidate, sep=separator)



# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.
    """
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    if "G3" not in df.columns:
        raise ValueError("preprocess_data requires the G3 column.")

    processed = df.copy()
    processed["at_risk"] = (processed["G3"] < 10).astype(int)
    processed = processed.drop(columns=["G1", "G2", "G3"], errors="ignore")

    categorical = processed.drop(columns=["at_risk"]).select_dtypes(
        include=["object", "category", "string"]
    ).columns
    if len(categorical):
        for column in categorical:
            processed[column] = processed[column].fillna("missing").astype(str)
        processed = pd.get_dummies(
            processed, columns=list(categorical), dummy_na=False, dtype=float
        )

    for column in processed.columns:
        if column == "at_risk":
            continue
        if processed[column].dtype == "bool":
            processed[column] = processed[column].astype(float)
        elif pd.api.types.is_numeric_dtype(processed[column]):
            processed[column] = processed[column].fillna(processed[column].median())
            minimum = processed[column].min()
            maximum = processed[column].max()
            if pd.isna(minimum) or pd.isna(maximum) or maximum == minimum:
                processed[column] = 0.0
            else:
                processed[column] = (
                    processed[column] - minimum
                ) / (maximum - minimum)

    processed = processed.astype(float)
    processed["at_risk"] = processed["at_risk"].astype(int)
    processed = processed.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return processed

# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)
    """
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
    except Exception as exc:
        raise NotImplementedError("sklearn is not available in the environment.") from exc

    if X_train is None:
        raise ValueError("X_train is required.")
    if y_train is None:
        raise ValueError("y_train is required.")

    X = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    numeric_columns = X.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [
        column for column in X.columns if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.08,
                max_depth=3,
                random_state=42,
            ),
        ),
    ])
    model.fit(X, y_train)
    return model

# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        self.n_features = None

    @staticmethod
    def _gini(y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y.astype(int), minlength=2)
        probabilities = counts / len(y)
        return 1.0 - float(np.dot(probabilities, probabilities))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows.")
        self.n_features = X.shape[1]
        self.tree = self._build(X, y, depth=0)
        return self

    def _build(self, X, y, depth):
        majority = int(Counter(y.tolist()).most_common(1)[0][0])
        node = {"prediction": majority}

        if len(np.unique(y)) == 1:
            return node
        if self.max_depth is not None and depth >= self.max_depth:
            return node
        if len(y) < 2:
            return node

        best_feature = None
        best_threshold = None
        best_gain = 0.0
        parent_gini = self._gini(y)

        for feature in range(X.shape[1]):
            values = X[:, feature]
            unique_values = np.unique(values)
            if len(unique_values) < 2:
                continue
            thresholds = (unique_values[:-1] + unique_values[1:]) / 2.0
            for threshold in thresholds:
                left = values <= threshold
                right = ~left
                if not np.any(left) or not np.any(right):
                    continue
                weighted_gini = (
                    len(y[left]) * self._gini(y[left])
                    + len(y[right]) * self._gini(y[right])
                ) / len(y)
                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = float(threshold)

        if best_feature is None:
            return node

        left = X[:, best_feature] <= best_threshold
        node.update({
            "feature": best_feature,
            "threshold": best_threshold,
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        })
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if self.tree is None:
            raise RuntimeError("DecisionTree must be fitted before prediction.")

        def traverse(row, node):
            if "feature" not in node:
                return node["prediction"]
            if row[node["feature"]] <= node["threshold"]:
                return traverse(row, node["left"])
            return traverse(row, node["right"])

        return np.asarray([traverse(row, self.tree) for row in X], dtype=int)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows.")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")

        sample_size = (
            len(X) if self.sample_size is None
            else min(int(self.sample_size), len(X))
        )
        if sample_size < 1:
            raise ValueError("sample_size must be at least 1.")

        rng = np.random.RandomState(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            indices = rng.choice(len(X), size=sample_size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[indices], y[indices])
            self.trees.append(tree)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if not self.trees:
            raise RuntimeError("RandomForest must be fitted before prediction.")

        predictions = np.vstack([tree.predict(X) for tree in self.trees])
        return np.asarray(
            [
                Counter(predictions[:, index].tolist()).most_common(1)[0][0]
                for index in range(predictions.shape[1])
            ],
            dtype=int,
        )
