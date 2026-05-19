import numpy as np
from sklearn.ensemble import RandomForestClassifier

import data_loader as dl
import model_split as ms
from model_utils import train_and_save_model, RANDOM_STATE


def main():
    np.random.seed(RANDOM_STATE)

    ds = dl.load("synth_classification")
    X, y = ds.X, ds.y
    feature_names = ds.feature_columns
    target_name = ds.target_columns[0]

    print(f"Feature names: {feature_names}")
    print(f"Target name: {target_name}")
    print(f"Task type: {ds.task_type.value}")

    X_train, X_test, y_train, y_test = ms.split_data(
        X, y, test_size=0.2, task="classification"
    )

    model = RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)

    clf, metadata, scores = train_and_save_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        save_path="random_forest.joblib",
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        target_name=target_name,
        additional_metadata={
            "chapter": "Chapter 8",
            "section": "8.2 Bagging (Bootstrap Aggregating)",
            "notebook_source": "CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb",
            "task": "classification",
            "data_source": "make_classification",
            "n_estimators": 10,
            "max_features": "sqrt",
            "ensemble_method": "RandomForest (Bagging)",
            "description": "RandomForestClassifier with 10 trees trained on make_classification data",
        },
        method="joblib",
    )

    print(f"\nTraining complete!")
    print(f"Train accuracy: {scores['train_score']:.4f}")
    print(f"Test accuracy: {scores['test_score']:.4f}")
    print(f"Model saved to: random_forest.joblib")

    return clf, metadata, scores


if __name__ == "__main__":
    main()
