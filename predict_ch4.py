"""
Chapter 4 Prediction Example

Only passes model path and sample data to predict_from_run.
ALL logic (metadata loading, field alignment, formatting) is delegated to the service.
"""

import numpy as np

from prediction_service import list_models, predict_from_run


def main():
    models = list_models()
    ch4_models = [m for m in models if "Chapter 4" in m["chapter"] or "model.pkl" in m["path"]]

    if not ch4_models:
        print("No Chapter 4 model found. Run train_ch4.py first.")
        return

    model_path = ch4_models[0]["path"]

    # Only pass: model_path + samples + output_format
    print(predict_from_run(
        model_path,
        [[170, 70, 30, 0], [180, 85, 55, 1], [160, 55, 25, 0], [175, 95, 70, 1]],
        output_format="text"
    ))

    print(predict_from_run(
        model_path,
        np.random.rand(3, 4),
        output_format="dataframe"
    ))

    result = predict_from_run(model_path, [[170, 70, 30, 0]], output_format="json")
    print(result)


if __name__ == "__main__":
    main()
