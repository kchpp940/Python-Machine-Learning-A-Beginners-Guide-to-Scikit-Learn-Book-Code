from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names: Optional[List[str]] = None):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        if hasattr(X, "columns") and self.feature_names is None:
            self.feature_names = list(X.columns)
        return self

    def transform(self, X):
        if self.feature_names and hasattr(X, "columns"):
            return X[self.feature_names].values
        return X


def build_preprocessing_pipeline(
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    impute_strategy: str = "median",
    scaling: str = "standard",
) -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy=impute_strategy)),
            (
                "scaler",
                StandardScaler() if scaling == "standard" else MinMaxScaler(),
            ),
        ]
    )

    if numeric_features is None and categorical_features is None:
        return Pipeline([("preprocessor", numeric_transformer)])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_transformer, numeric_features))
    if categorical_features:
        from sklearn.preprocessing import OneHotEncoder
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_transformer, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline([("preprocessor", preprocessor)])


def build_full_pipeline(
    model: Any,
    preprocessing: Optional[Pipeline] = None,
) -> Pipeline:
    steps = []
    if preprocessing is not None:
        steps.extend(preprocessing.steps)
    steps.append(("model", model))
    return Pipeline(steps=steps)
