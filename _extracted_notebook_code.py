# From CHAPTER 4 SUPERVISED LEARNING .ipynb - cell ch4-save-model-pkl
# Save the trained model using unified ModelService
from model_service import ModelService

service = ModelService()

feature_cols = ['Height', 'Weight', 'Age', 'Gender']
target_col = 'Health Condition'

# Use unified save_run from model_service
metadata = service.save_run(
    model=tree,
    run_id="model.pkl",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    feature_names=feature_cols,
    target_name=target_col,
    tags={
        "chapter": "Chapter 4",
        "section": "4.3 Decision Trees",
        "task": "classification",
        "data_source": "synthetic_health_data",
        "max_depth": 3,
        "notebook_source": "CHAPTER 4 SUPERVISED LEARNING .ipynb",
        "description": "DecisionTreeClassifier trained on synthetic health data with 4 features",
    },
    method="pickle"
)

print(f"Model saved as run_id: model.pkl")
print(f"  Train accuracy: {metadata['scores']['train_score']:.4f}")
print(f"  Test accuracy: {metadata['scores']['test_score']:.4f}")
print(f"  Features: {metadata['feature_names']}")
print(f"  sklearn version: {metadata['sklearn_version']}")

# === Demo: Load and predict using unified predict_from_run
print("\n--- Demo: Predict using predict_from_run ---")

result = service.predict_from_run(
    run_id="model.pkl",
    X=X_test[:5],
    return_probs=True
)

print(f"Model: {result.model_type} (Chapter: {result.chapter})")
print(f"Features: {result.feature_names}")
print(f"\nPredictions DataFrame:")
print(result.to_dataframe())
print(f"\nActual values:   {y_test[:5].values}")
print(f"Match: {all(result.predictions == tree.predict(X_test[:5]))}")



# From CHAPTER 4 SUPERVISED LEARNING .ipynb - cell model-utils-load-predict-ch4
# Unified prediction using ModelService (Chapter 4 model)
from model_service import ModelService
import numpy as np
import pandas as pd

service = ModelService()

# List all available runs
runs = service.list_runs()
print("Available models:")
for r in runs:
    print(f"  - {r['run_id']} ({r['chapter']}, {r['model_type']}, {r['n_features']} features)")

# Find Chapter 4 model
ch4_runs = [r for r in runs if "Chapter 4" in r["chapter"] or "model.pkl" in r["run_id"]]
if ch4_runs:
    run_id = ch4_runs[0]["run_id"]
    print(f"\nUsing model: {run_id}")
    
    n_features = ch4_runs[0]["n_features"]
    feature_names = ch4_runs[0]["feature_names"]
    
    sample_df = pd.DataFrame(
        np.random.rand(5, n_features),
        columns=feature_names
    )
    print(f"\nSample input:\n{sample_df}")
    
    result = service.predict_from_run(run_id, sample_df, return_probs=True)
    print(f"\n{result}")
    print("\nFormatted predictions:")
    print(result.to_dataframe())
else:
    print("\nNo Chapter 4 model found. Run the training cells above first.")



# From CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb - cell model-utils-usage-ch7
# Unified ModelService - list all saved runs
from model_service import ModelService
import numpy as np

service = ModelService()
runs = service.list_runs()
print("Available models:")
for r in sorted(runs, key=lambda x: x["chapter"]):
    print(f"  - {r['run_id']}")
    print(f"    Chapter: {r['chapter']}, Type: {r['model_type']}, Features: {r['n_features']}")



# From CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb - cell model-utils-load-predict-ch7
# Unified prediction using ModelService (Chapter 7 model)
from model_service import ModelService
import numpy as np
import pandas as pd

service = ModelService()

runs = service.list_runs()
ch7_runs = [r for r in runs if "Chapter 7" in r["chapter"]]

if ch7_runs:
    run_id = ch7_runs[0]["run_id"]
    n_features = ch7_runs[0]["n_features"]
    feature_names = ch7_runs[0]["feature_names"]
    
    print(f"Using model: {run_id}")
    print(f"Model type: {ch7_runs[0]['model_type']}")
    print(f"Expected features: {feature_names}")
    
    X_sample = pd.DataFrame(
        np.random.rand(3, n_features),
        columns=feature_names
    )
    
    result = service.predict_from_run(run_id, X_sample, return_probs=True)
    print(f"\n{result}")
    print("\nPredictions with probabilities:")
    print(result.to_dataframe())
else:
    print("Run the training cells above first to generate the Chapter 7 model.")



# From CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb - cell model-utils-usage-ch8
# Unified ModelService - list all saved runs
from model_service import ModelService
import numpy as np

service = ModelService()
runs = service.list_runs()
print("Available models:")
for r in sorted(runs, key=lambda x: x["chapter"]):
    print(f"  - {r['run_id']}")
    print(f"    Chapter: {r['chapter']}, Type: {r['model_type']}, Features: {r['n_features']}")



# From CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb - cell model-utils-load-predict-ch8
# Unified prediction using ModelService (Chapter 8 model)
from model_service import ModelService
import numpy as np
import pandas as pd

service = ModelService()

runs = service.list_runs()
ch8_runs = [r for r in runs if "random_forest.joblib" in r["run_id"] or "Chapter 8" in r["chapter"]]

if ch8_runs:
    run_id = ch8_runs[0]["run_id"]
    n_features = ch8_runs[0]["n_features"]
    feature_names = ch8_runs[0]["feature_names"]
    
    print(f"Using model: {run_id}")
    print(f"Model type: {ch8_runs[0]['model_type']}")
    print(f"Expected features: {feature_names}")
    
    X_sample = pd.DataFrame(
        np.random.rand(3, n_features),
        columns=feature_names
    )
    result = service.predict_from_run(run_id, X_sample, return_probs=True)
    print(f"\n{result}")
    print("\nPredictions with probabilities:")
    print(result.to_dataframe())
    
    print("\n--- Batch prediction example ---")
    batch_df = pd.DataFrame(
        np.random.rand(20, n_features),
        columns=feature_names
    )
    batch_result = service.predict_from_run(run_id, batch_df, return_probs=True)
    print(f"Batch predictions: {len(batch_result.predictions)} samples")
    print(f"Average confidence: {batch_result.confidence.mean():.4f}")
else:
    print("Run the training cells above first to generate random_forest.joblib")


