"""
Chapter 8 Prediction Example

Only passes model path and sample data to predict_from_run.
ALL logic (metadata loading, field alignment, formatting) is delegated to the service.
"""

import numpy as np

from prediction_service import list_models, predict_from_run


def main():
    models = list_models()
    ch8_models = [m for m in models if "random_forest.joblib" in m["path"] or "Chapter 8" in m["chapter"]]

    if not ch8_models:
        print("No Chapter 8 model found. Run train_ch8.py first.")
        return

    model_path = ch8_models[0]["path"]
    n_features = ch8_models[0]["n_features"]

    # Only pass: model_path + samples + output_format
    np.random.seed(42)
    print(predict_from_run(model_path, np.random.rand(4, n_features), output_format="text"))
    print(predict_from_run(model_path, np.random.rand(3, n_features), output_format="dataframe"))
    print(predict_from_run(model_path, np.random.rand(20, n_features), output_format="json"))


if __name__ == "__main__":
    main()
