"""
Model Usage Examples
====================

This file demonstrates how to use the unified model management system
for training, saving, loading, and predicting with scikit-learn models.

Usage in Jupyter Notebooks:
---------------------------
1. Import the utilities
2. Train and save models (or load pre-trained models)
3. Make predictions with automatic validation

"""

import numpy as np
import pandas as pd

from model_utils import (
    save_model,
    load_model,
    predict,
    predict_proba,
    train_and_save_model,
    load_and_predict,
    RANDOM_STATE,
)
from model_split import split_data, mse, accuracy


def example_train_and_save():
    """Example: Train a model and save it with metadata"""
    print("=" * 60)
    print("Example 1: Train and Save a Model")
    print("=" * 60)

    from sklearn.linear_model import LogisticRegression
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=1000, n_features=5, n_classes=2, random_state=RANDOM_STATE
    )

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)

    feature_names = ["age", "income", "score", "level", "activity"]
    target_name = "churn"

    model, metadata, scores = train_and_save_model(
        model=LogisticRegression(random_state=RANDOM_STATE),
        X_train=X_train,
        y_train=y_train,
        save_path="models/example_model.joblib",
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        target_name=target_name,
        additional_metadata={
            "description": "Customer churn prediction model",
            "department": "Marketing",
        },
    )

    print(f"Model saved! Train accuracy: {scores['train_score']:.4f}")
    print(f"Test accuracy: {scores['test_score']:.4f}")
    print(f"Metadata keys: {list(metadata.keys())}")

    return model, metadata, X_test, y_test


def example_load_and_predict():
    """Example: Load a saved model and make predictions"""
    print("\n" + "=" * 60)
    print("Example 2: Load Model and Predict")
    print("=" * 60)

    model, metadata = load_model("random_forest.joblib")

    print(f"\nLoaded model: {type(model).__name__}")
    print(f"Features: {metadata.get('feature_names', 'N/A')}")
    print(f"Chapter: {metadata.get('chapter', 'N/A')}")
    print(f"Section: {metadata.get('section', 'N/A')}")

    n_features = metadata.get("n_features", 10)
    X_new = np.random.rand(3, n_features)

    predictions = predict(model, X_new, metadata)
    print(f"\nPredictions for new data: {predictions}")

    if hasattr(model, "predict_proba"):
        proba = predict_proba(model, X_new, metadata)
        print(f"Prediction probabilities:\n{proba}")

    return model, metadata


def example_load_from_notebook():
    """Example: How to use in a notebook with saved model"""
    print("\n" + "=" * 60)
    print("Example 3: Quick Load and Predict (Notebook Style)")
    print("=" * 60)

    X_new = np.random.rand(5, 10)

    predictions = load_and_predict(
        "random_forest.joblib",
        X_new,
        predict_method="predict",
    )

    print(f"Predictions: {predictions}")

    return predictions


def example_verify_feature_match():
    """Example: Feature validation catches mismatches"""
    print("\n" + "=" * 60)
    print("Example 4: Feature Validation")
    print("=" * 60)

    model, metadata = load_model("model.pkl", verbose=False)

    print(f"Model expects {metadata['n_features']} features: {metadata['feature_names']}")

    X_correct = np.random.rand(3, 4)
    predictions = predict(model, X_correct, metadata)
    print(f"Correct features (4): Predictions OK - {predictions}")

    try:
        X_wrong = np.random.rand(3, 5)
        predictions = predict(model, X_wrong, metadata)
        print(f"Wrong features (5): Should have failed!")
    except Exception as e:
        print(f"Wrong features (5): Correctly caught error - {type(e).__name__}: {e}")


if __name__ == "__main__":
    import os
    os.makedirs("models", exist_ok=True)

    print("\n" + "#" * 60)
    print("# MODEL UTILS USAGE EXAMPLES")
    print("#" * 60)

    example_train_and_save()
    example_load_and_predict()
    example_load_from_notebook()
    example_verify_feature_match()

    print("\n" + "#" * 60)
    print("# ALL EXAMPLES COMPLETED SUCCESSFULLY")
    print("#" * 60 + "\n")
