# From CHAPTER 4 SUPERVISED LEARNING .ipynb - cell ch4-save-model-pkl
# Save the trained model using model_utils (records metadata automatically)
from src import get_model_path, get_metadata_path
from model_utils import train_and_save_model, load_model
from prediction_service import predict
import sklearn

feature_cols = ['Height', 'Weight', 'Age', 'Gender']
target_col = 'Health Condition'

# Use unified train_and_save_model from model_utils
model, metadata, scores = train_and_save_model(
    model=tree,
    X_train=X_train,
    y_train=y_train,
    save_path=str(get_model_path("chapter4_decision_tree")),
    X_test=X_test,
    y_test=y_test,
    feature_names=feature_cols,
    target_name=target_col,
    additional_metadata={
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

print(f"✅ Model saved to {get_model_path('chapter4_decision_tree')}")
print(f"   Train accuracy: {scores['train_score']:.4f}")
print(f"   Test accuracy: {scores['test_score']:.4f}")
print(f"   Features: {feature_cols}")
print(f"   sklearn version: {metadata['sklearn_version']}")

# === Demo: Load and predict using unified prediction_service ===
print("\n--- Demo: Load saved model and make predictions (using prediction_service) ---")

# Use prediction_service for unified prediction flow
result = predict(str(get_model_path("chapter4_decision_tree")), X_test[:5], return_probs=True)

print(f"Model: {result.model_type} (Chapter: {result.chapter})")
print(f"Features: {result.feature_names}")
print(f"\nPredictions DataFrame:")
print(result.to_dataframe())
print(f"\nActual values:   {y_test[:5].values}")
print(f"Match: {all(result.predictions == tree.predict(X_test[:5]))}")



# From CHAPTER 4 SUPERVISED LEARNING .ipynb - cell model-utils-load-predict-ch4
# Unified prediction using prediction_service (Chapter 4 model)
from prediction_service import list_models, predict

# List all available models
models = list_models()
print("Available models:")
for m in models:
    print(f"  - {m['path']} ({m['chapter']}, {m['model_type']}, {m['n_features']} features)")

# Find Chapter 4 model
ch4_models = [m for m in models if "Chapter 4" in m["chapter"] or str(get_model_path("chapter4_decision_tree")) in m["path"]]
if ch4_models:
    model_path = ch4_models[0]["path"]
    print(f"\nUsing model: {model_path}")
    
    # Generate sample data matching the model's feature names
    import numpy as np
    import pandas as pd
    
    n_features = ch4_models[0]["n_features"]
    feature_names = ch4_models[0]["feature_names"]
    
    # Create sample input as DataFrame with correct feature names
    sample_df = pd.DataFrame(
        np.random.rand(5, n_features),
        columns=feature_names
    )
    print(f"\nSample input:\n{sample_df}")
    
    # Unified prediction - automatically validates features and returns formatted results
    result = predict(model_path, sample_df, return_probs=True)
    print(f"\n{result}")
    print("\nFormatted predictions:")
    print(result.to_dataframe())
else:
    print("\nNo Chapter 4 model found. Run the training cells above first.")



# From CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb - cell model-utils-usage-ch7
# Unified prediction service - list available models
from prediction_service import list_models, predict, PredictionService
import numpy as np

# List all available models using unified service
models = list_models()
print("Available models:")
for m in sorted(models, key=lambda x: x["chapter"]):
    print(f"  - {m['path']}")
    print(f"    Chapter: {m['chapter']}, Type: {m['model_type']}, Features: {m['n_features']}")



# From CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb - cell model-utils-load-predict-ch7
# Unified prediction using prediction_service (Chapter 7 model)
from prediction_service import predict, list_models
import numpy as np

# Find Chapter 7 model
models = list_models()
ch7_models = [m for m in models if "Chapter 7" in m["chapter"]]

if ch7_models:
    model_path = ch7_models[0]["path"]
    n_features = ch7_models[0]["n_features"]
    feature_names = ch7_models[0]["feature_names"]
    
    print(f"Using model: {model_path}")
    print(f"Model type: {ch7_models[0]['model_type']}")
    print(f"Expected features: {feature_names}")
    
    # Generate sample data
    X_sample = pd.DataFrame(
        np.random.rand(3, n_features),
        columns=feature_names
    )
    print(f"\nSample input shape: {X_sample.shape}")
    
    # Unified prediction - single call handles everything
    result = predict(model_path, X_sample, return_probs=True)
    print(f"\n{result}")
    print("\nPredictions with probabilities:")
    print(result.to_dataframe())
else:
    print("Run train_ch7.py first to generate the Chapter 7 model.")



# From CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb - cell model-utils-usage-ch8
# Unified prediction service - list available models
from prediction_service import list_models, predict, PredictionService
import numpy as np

# List all available models using unified service
models = list_models()
print("Available models:")
for m in sorted(models, key=lambda x: x["chapter"]):
    print(f"  - {m['path']}")
    print(f"    Chapter: {m['chapter']}, Type: {m['model_type']}, Features: {m['n_features']}")



# From CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb - cell model-utils-load-predict-ch8
# Unified prediction using prediction_service (Chapter 8 model)
from prediction_service import predict, list_models, PredictionService
import numpy as np
import pandas as pd

# Find Chapter 8 model
models = list_models()
ch8_models = [m for m in models if str(get_model_path("chapter8_random_forest")) in m["path"] or "Chapter 8" in m["chapter"]]

if ch8_models:
    model_path = ch8_models[0]["path"]
    n_features = ch8_models[0]["n_features"]
    feature_names = ch8_models[0]["feature_names"]
    
    print(f"Using model: {model_path}")
    print(f"Model type: {ch8_models[0]['model_type']}")
    print(f"Expected features: {feature_names}")
    
    # Generate sample data
    X_sample = pd.DataFrame(
        np.random.rand(3, n_features),
        columns=feature_names
    )
    print(f"\nSample input shape: {X_sample.shape}")
    
    # Unified prediction - single call handles everything
    result = predict(model_path, X_sample, return_probs=True)
    print(f"\n{result}")
    print("\nPredictions with probabilities:")
    print(result.to_dataframe())
    
    # Batch prediction example
    print("\n--- Batch prediction example ---")
    service = PredictionService()
    batch_df = pd.DataFrame(
        np.random.rand(20, n_features),
        columns=feature_names
    )
    batch_result = service.predict_batch(model_path, batch_df, chunk_size=10)
    print(f"Batch predictions: {len(batch_result.predictions)} samples")
    print(f"Average confidence: {batch_result.confidence.mean():.4f}")
else:
    print(f"Run train_ch8.py first to generate {get_model_path('chapter8_random_forest')}")


