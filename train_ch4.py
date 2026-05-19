import numpy as np
from sklearn.tree import DecisionTreeClassifier

import data_loader as dl
import model_split as ms
from model_utils import train_and_save_model, RANDOM_STATE


def main():
    np.random.seed(RANDOM_STATE)

    ds = dl.load("health_data")
    X, y = ds.X, ds.y
    feature_names = ds.feature_columns
    target_name = ds.target_columns[0]

    print(f"Feature names: {feature_names}")
    print(f"Target name: {target_name}")
    print(f"Task type: {ds.task_type.value}")

    X_train, X_test, y_train, y_test = ms.split_data(
        X, y, test_size=0.2, task="classification"
    )

    model = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)

    clf, metadata, scores = train_and_save_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        save_path="model.pkl",
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        target_name=target_name,
        additional_metadata={
            "chapter": "Chapter 4",
            "section": "4.3 Decision Trees",
            "notebook_source": "CHAPTER 4 SUPERVISED LEARNING .ipynb",
            "task": "classification",
            "data_source": "synthetic_health_data",
            "max_depth": 3,
            "description": "DecisionTreeClassifier trained on synthetic health data with 4 features",
        },
        method="pickle",
    )

    print(f"\nTraining complete!")
    print(f"Train accuracy: {scores['train_score']:.4f}")
    print(f"Test accuracy: {scores['test_score']:.4f}")
    print(f"Model saved to: model.pkl")
    print(f"Metadata saved to: model_metadata.json")

    return clf, metadata, scores


if __name__ == "__main__":
    main()
