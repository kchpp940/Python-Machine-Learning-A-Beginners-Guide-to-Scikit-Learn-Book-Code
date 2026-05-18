import os
import json
import numpy as np
import sklearn

from model_utils import load_model, predict, load_and_predict, RANDOM_STATE


def list_model_files():
    model_files = []
    for f in os.listdir("."):
        if f.endswith(".pkl") or f.endswith(".joblib"):
            model_files.append(f)
    if os.path.exists("models"):
        for f in os.listdir("models"):
            if f.endswith(".pkl") or f.endswith(".joblib"):
                model_files.append(os.path.join("models", f))
    return sorted(model_files)


def verify_model(model_path):
    print("\n" + "=" * 60)
    print(f"Verifying: {model_path}")
    print("=" * 60)

    try:
        model, metadata = load_model(model_path, check_version=True, verbose=True)
    except Exception as e:
        print(f"FAILED to load model: {e}")
        return False

    print("\nMetadata Summary:")
    print(f"  - sklearn_version: {metadata.get('sklearn_version', 'N/A')}")
    print(f"  - python_version: {metadata.get('python_version', 'N/A')}")
    print(f"  - model_type: {metadata.get('model_info', {}).get('model_type', 'N/A')}")
    print(f"  - n_features: {metadata.get('n_features', 'N/A')}")
    print(f"  - feature_names: {metadata.get('feature_names', 'N/A')}")
    print(f"  - target_name: {metadata.get('target_name', 'N/A')}")
    print(f"  - chapter: {metadata.get('chapter', 'N/A')}")
    print(f"  - section: {metadata.get('section', 'N/A')}")
    print(f"  - scores: {metadata.get('scores', 'N/A')}")

    n_features = metadata.get("n_features", 10)
    np.random.seed(RANDOM_STATE)
    X_test = np.random.rand(5, n_features)

    try:
        predictions = predict(model, X_test, metadata, validate=True)
        print(f"\nPrediction test PASSED:")
        print(f"  - Input shape: {X_test.shape}")
        print(f"  - Predictions: {predictions}")
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(X_test)
                print(f"  - Predict_proba shape: {proba.shape}")
            except Exception as e:
                print(f"  - Predict_proba skipped: {e}")
    except Exception as e:
        print(f"\nPrediction test FAILED: {e}")
        return False

    metadata_path = model_path.rsplit(".", 1)[0] + "_metadata.json"
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            saved_metadata = json.load(f)
        print(f"\nMetadata file verified: {metadata_path}")
    else:
        print(f"\nWARNING: No metadata file found at {metadata_path}")

    return True


def main():
    print("#" * 60)
    print("# MODEL VERIFICATION")
    print("#" * 60)
    print(f"Current sklearn version: {sklearn.__version__}")
    print(f"Current working directory: {os.getcwd()}")

    model_files = list_model_files()

    if not model_files:
        print("\nNo model files found!")
        return False

    print(f"\nFound {len(model_files)} model file(s):")
    for f in model_files:
        print(f"  - {f}")

    all_passed = True
    for model_path in model_files:
        if not verify_model(model_path):
            all_passed = False

    print("\n" + "#" * 60)
    if all_passed:
        print("# ALL MODELS VERIFIED SUCCESSFULLY!")
    else:
        print("# SOME MODELS FAILED VERIFICATION")
    print("#" * 60 + "\n")

    return all_passed


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
