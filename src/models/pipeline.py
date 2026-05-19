from typing import List, Dict, Any, Optional, Union, Tuple
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer


def build_preprocessing_pipeline(
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    numeric_strategy: str = "mean",
    categorical_strategy: str = "most_frequent",
    scaler: str = "standard",
) -> ColumnTransformer:
    transformers = []

    if numeric_features:
        numeric_steps = [
            ("imputer", SimpleImputer(strategy=numeric_strategy)),
        ]
        if scaler == "standard":
            numeric_steps.append(("scaler", StandardScaler()))
        elif scaler == "minmax":
            numeric_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_features))

    if categorical_features:
        categorical_steps = [
            ("imputer", SimpleImputer(strategy=categorical_strategy)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("categorical", Pipeline(categorical_steps), categorical_features))

    return ColumnTransformer(transformers=transformers)


def build_full_pipeline(
    preprocessor: ColumnTransformer,
    model: Any,
) -> Pipeline:
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def build_classification_pipeline(
    model: Any,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> Pipeline:
    preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)
    return build_full_pipeline(preprocessor, model)


def build_regression_pipeline(
    model: Any,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
) -> Pipeline:
    preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)
    return build_full_pipeline(preprocessor, model)


def print_pipeline_steps(pipeline: Pipeline) -> None:
    print("\n" + "="*60)
    print("  Pipeline Steps")
    print("="*60)
    for i, (name, step) in enumerate(pipeline.named_steps.items(), 1):
        print(f"  {i}. {name}: {type(step).__name__}")
        if hasattr(step, "get_params"):
            params = step.get_params()
            if "steps" in params:
                for j, (sub_name, sub_step) in enumerate(step.named_steps.items(), 1):
                    print(f"     {j}. {sub_name}: {type(sub_step).__name__}")
    print("="*60 + "\n")
