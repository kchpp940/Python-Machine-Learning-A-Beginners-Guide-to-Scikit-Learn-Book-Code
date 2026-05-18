import json
import os

notebook_path = '/Users/pkcha/Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code/CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

def find_cell_by_id(cells, cell_id):
    for i, cell in enumerate(cells):
        if cell.get('id') == cell_id:
            return i, cell
    return None, None

def modify_cell_c364caf8(cell):
    """Overfitting example - replace np.random with make_regression"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "from sklearn.datasets import make_regression\n",
        "\n",
        "# Generate random data\n",
        "X, y = make_regression(n_samples=50, n_features=1, noise=10, random_state=dl.RANDOM_STATE)\n",
        "y = y.reshape(-1, 1)\n",
        "info = dl.get_dataset_info('synth_regression')\n",
        "feature_names = info.feature_columns[:1]\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit polynomial regression model\n",
        "from sklearn.preprocessing import PolynomialFeatures\n",
        "from sklearn.linear_model import LinearRegression\n",
        "\n",
        "degrees = [1, 20]\n",
        "\n",
        "for degree in degrees:\n",
        "    poly_features = PolynomialFeatures(degree=degree, include_bias=False)\n",
        "    X_poly = poly_features.fit_transform(X)\n",
        "    lin_reg = LinearRegression()\n",
        "    lin_reg.fit(X_poly, y)\n",
        "    y_pred = lin_reg.predict(X_poly)\n",
        "    \n",
        "    # Plot data and model predictions\n",
        "    plt.scatter(X, y)\n",
        "    plt.plot(X, y_pred, label='degree={}'.format(degree))\n",
        "    plt.legend()\n",
        "    plt.show()\n",
        "    \n",
        "    # Calculate mean squared error\n",
        "    mse = ms.mse(y, y_pred)\n",
        "    print('Degree {}: MSE = {}'.format(degree, mse))"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_b9bbecad(cell):
    """Underfitting example - replace np.random with make_regression"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "from sklearn.datasets import make_regression\n",
        "\n",
        "# Generate random data\n",
        "X, y = make_regression(n_samples=50, n_features=1, noise=20, random_state=dl.RANDOM_STATE)\n",
        "y = y.reshape(-1, 1)\n",
        "info = dl.get_dataset_info('synth_regression')\n",
        "feature_names = info.feature_columns[:1]\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit linear regression model\n",
        "from sklearn.linear_model import LinearRegression\n",
        "\n",
        "lin_reg = LinearRegression()\n",
        "lin_reg.fit(X, y)\n",
        "y_pred = lin_reg.predict(X)\n",
        "\n",
        "# Plot data and regression line\n",
        "plt.scatter(X, y)\n",
        "plt.plot(X, y_pred, color='red')\n",
        "plt.title('Underfitting Example')\n",
        "plt.xlabel('X')\n",
        "plt.ylabel('y')\n",
        "plt.show()\n",
        "\n",
        "# Compute mean squared error\n",
        "mse = ms.mse(y, y_pred)\n",
        "print(f\"Mean Squared Error: {mse}\")"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_346feeef(cell):
    """Simple random sampling - replace np.random with dl.make_dataset"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "\n",
        "# Generate a random dataset with 1000 rows and 5 columns\n",
        "X, y = dl.make_dataset('synth_regression_small')\n",
        "info = dl.get_dataset_info('synth_regression_small')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split the dataset into training and testing sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.3, task=\"regression\")\n",
        "\n",
        "# Print the number of rows in the training and testing sets\n",
        "print(\"Number of rows in the training set:\", len(X_train))\n",
        "print(\"Number of rows in the testing set:\", len(X_test))"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_613bcb43(cell):
    """Stratified sampling - replace with dl.make_dataset('synth_classification_small')"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "\n",
        "# Create a random dataset with 1000 samples and 5 features\n",
        "X, y = dl.make_dataset('synth_classification_small')\n",
        "info = dl.get_dataset_info('synth_classification_small')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Create an instance of StratifiedShuffleSplit with 5 splits and a test size of 0.2\n",
        "strat_split = ms.stratified_shuffle_split(n_splits=5, test_size=0.2)\n",
        "\n",
        "# Iterate over each split and print the train and test indices\n",
        "for train_index, test_index in strat_split.split(X, y):\n",
        "    print(\"TRAIN:\", train_index)\n",
        "    print(\"TEST:\", test_index)\n",
        "    X_train, X_test = X[train_index], X[test_index]\n",
        "    y_train, y_test = y[train_index], y[test_index]"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_645bb332(cell):
    """K-fold cross-validation - replace with dl.make_dataset('synth_classification_multiclass')"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import pandas as pd\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "\n",
        "# Load data\n",
        "X, y = dl.make_dataset('synth_classification_multiclass')\n",
        "info = dl.get_dataset_info('synth_classification_multiclass')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Create StratifiedKFold object\n",
        "skf = ms.stratified_kfold(n_splits=5)\n",
        "\n",
        "# Initialize model\n",
        "model = LogisticRegression(max_iter=1000, random_state=dl.RANDOM_STATE)\n",
        "\n",
        "# Create empty lists to store results\n",
        "accuracy_scores = []\n",
        "precision_scores = []\n",
        "recall_scores = []\n",
        "f1_scores = []\n",
        "\n",
        "# Perform Stratified K-fold cross-validation\n",
        "for train_index, test_index in skf.split(X, y):\n",
        "    # Split the data into train and test sets\n",
        "    X_train, X_test = X[train_index], X[test_index]\n",
        "    y_train, y_test = y[train_index], y[test_index]\n",
        "\n",
        "    # Train the model on the train set\n",
        "    model.fit(X_train, y_train)\n",
        "\n",
        "    # Test the model on the test set\n",
        "    y_pred = model.predict(X_test)\n",
        "\n",
        "    # Calculate evaluation metrics\n",
        "    accuracy = ms.accuracy(y_test, y_pred)\n",
        "    precision = ms.precision(y_test, y_pred, average='macro', zero_division=0)\n",
        "    recall = ms.recall(y_test, y_pred, average='macro', zero_division=0)\n",
        "    f1 = ms.f1(y_test, y_pred, average='macro', zero_division=0)\n",
        "\n",
        "    # Append results to the lists\n",
        "    accuracy_scores.append(accuracy)\n",
        "    precision_scores.append(precision)\n",
        "    recall_scores.append(recall)\n",
        "    f1_scores.append(f1)\n",
        "\n",
        "# Print the average results\n",
        "print(\"Average Accuracy:\", sum(accuracy_scores)/len(accuracy_scores))\n",
        "print(\"Average Precision:\", sum(precision_scores)/len(precision_scores))\n",
        "print(\"Average Recall:\", sum(recall_scores)/len(recall_scores))\n",
        "print(\"Average F1-Score:\", sum(f1_scores)/len(f1_scores))"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_68aef731(cell):
    """Manual tuning - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "from sklearn.svm import SVC\n",
        "\n",
        "# Generate random dataset\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split the data into training and testing sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.2, task=\"classification\")\n",
        "\n",
        "# Initialize the SVM classifier\n",
        "clf = SVC()\n",
        "\n",
        "# Manually set hyperparameters\n",
        "clf.kernel = 'rbf'  # radial basis function kernel\n",
        "clf.C = 20  # regularization parameter\n",
        "clf.gamma = 0.2  # kernel coefficient for rbf kernel\n",
        "\n",
        "# Train the model on the training data\n",
        "clf.fit(X_train, y_train)\n",
        "\n",
        "# Predict the labels for the test data\n",
        "y_pred = clf.predict(X_test)\n",
        "\n",
        "# Evaluate the performance of the model\n",
        "accuracy = ms.accuracy(y_test, y_pred)\n",
        "print('Accuracy:', accuracy)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_a98343f4(cell):
    """Grid Search - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "# Generate random data\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split data into training and test sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.3, task=\"classification\")\n",
        "\n",
        "# Define the parameter grid to search over\n",
        "param_grid = {\n",
        "    'n_estimators': [10, 50, 100, 150, 200],\n",
        "    'max_depth': [None, 5, 10, 15],\n",
        "    'min_samples_split': [2, 5, 10],\n",
        "    'min_samples_leaf': [1, 2, 4]\n",
        "}\n",
        "\n",
        "# Create the model to use for hyperparameter tuning\n",
        "rfc = RandomForestClassifier(random_state=dl.RANDOM_STATE)\n",
        "\n",
        "# Perform grid search using 5-fold cross validation\n",
        "grid_search = ms.grid_search(rfc, param_grid, X_train, y_train, task=\"classification\")\n",
        "\n",
        "# Print the best parameters and score\n",
        "print(f\"Best parameters: {grid_search.best_params_}\")\n",
        "print(f\"Best score: {grid_search.best_score_}\")\n",
        "\n",
        "# Evaluate the model on the test set using the best parameters\n",
        "best_rfc = grid_search.best_estimator_\n",
        "y_pred = best_rfc.predict(X_test)\n",
        "accuracy = ms.accuracy(y_test, y_pred)\n",
        "print(f\"Accuracy on test set: {accuracy}\")"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_131e0589(cell):
    """Random Search - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "# Generate random dataset\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split data into training and testing sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.2, task=\"classification\")\n",
        "\n",
        "# Define parameter grid\n",
        "param_dist = {\"n_estimators\": [10, 50, 100, 200, 500],\n",
        "              \"max_depth\": [2, 5, 10, 20, None],\n",
        "              \"min_samples_split\": [2, 5, 10, 20],\n",
        "              \"min_samples_leaf\": [1, 2, 4, 8],\n",
        "              \"max_features\": ['sqrt', 'log2', None]}\n",
        "\n",
        "# Define classifier\n",
        "rfc = RandomForestClassifier(random_state=dl.RANDOM_STATE)\n",
        "\n",
        "# Create randomized search object\n",
        "random_search = ms.random_search(rfc, param_dist, X_train, y_train, task=\"classification\", n_iter=50)\n",
        "\n",
        "# Print best hyperparameters\n",
        "print(\"Best Hyperparameters:\", random_search.best_params_)\n",
        "\n",
        "# Evaluate best model on test data\n",
        "best_rfc = random_search.best_estimator_\n",
        "y_pred = best_rfc.predict(X_test)\n",
        "accuracy = ms.accuracy(y_test, y_pred)\n",
        "print(\"Accuracy:\", accuracy)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_45d54b0f(cell):
    """Bayesian Optimization - replace np.random"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "from sklearn.ensemble import RandomForestRegressor\n",
        "\n",
        "# Generate random data\n",
        "X, y = dl.make_dataset('synth_regression_small')\n",
        "info = dl.get_dataset_info('synth_regression_small')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Define the model to be optimized\n",
        "def rf_cv(n_estimators, min_samples_split, max_features):\n",
        "    estimator = RandomForestRegressor(\n",
        "        n_estimators=int(n_estimators),\n",
        "        min_samples_split=int(min_samples_split),\n",
        "        max_features=min(max_features, 0.999),\n",
        "        random_state=dl.RANDOM_STATE\n",
        "    )\n",
        "    cval = ms.cross_validation(estimator, X, y, task=\"regression\", cv=4)\n",
        "    return cval.mean()\n",
        "\n",
        "# Set the parameter bounds for Bayesian Optimization\n",
        "pbounds = {\n",
        "    'n_estimators': (10, 250),\n",
        "    'min_samples_split': (2, 25),\n",
        "    'max_features': (0.1, 0.999)\n",
        "}\n",
        "\n",
        "# Run the Bayesian Optimization process if bayes_opt is installed\n",
        "try:\n",
        "    from bayes_opt import BayesianOptimization\n",
        "    optimizer = BayesianOptimization(\n",
        "        f=rf_cv,\n",
        "        pbounds=pbounds,\n",
        "        random_state=dl.RANDOM_STATE,\n",
        "    )\n",
        "    optimizer.maximize(init_points=5, n_iter=10)\n",
        "    \n",
        "    # Print the best parameters found by the optimization process\n",
        "    print(optimizer.max)\n",
        "except ImportError:\n",
        "    print(\"bayes_opt package not installed. Install with: pip install bayesian-optimization\")\n",
        "    # Show example of how to call the function\n",
        "    print(\"\\nExample function call:\")\n",
        "    result = rf_cv(n_estimators=100, min_samples_split=2, max_features=0.5)\n",
        "    print(f\"Sample score with default params: {result}\")"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_f6fe7dfb(cell):
    """Permutation Importance - replace make_regression"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "from sklearn.ensemble import RandomForestRegressor\n",
        "import numpy as np\n",
        "\n",
        "# Generate a synthetic dataset for regression\n",
        "X, y = dl.make_dataset('synth_regression')\n",
        "info = dl.get_dataset_info('synth_regression')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit a random forest model\n",
        "rf = RandomForestRegressor(random_state=dl.RANDOM_STATE)\n",
        "rf.fit(X, y)\n",
        "\n",
        "# Initialize an empty dictionary to store the permutation importances\n",
        "perm_importances = {}\n",
        "\n",
        "# Iterate over each feature\n",
        "for feature in range(X.shape[1]):\n",
        "    # Shuffle the values of the feature\n",
        "    X_shuffled = X.copy()\n",
        "    X_shuffled[:, feature] = np.random.permutation(X_shuffled[:, feature])\n",
        "\n",
        "    # Compute the model's performance on the shuffled dataset\n",
        "    y_pred = rf.predict(X_shuffled)\n",
        "    score = ms.mse(y, y_pred)\n",
        "\n",
        "    # Store the feature's permutation importance\n",
        "    perm_importances[feature] = score\n",
        "\n",
        "# Print the permutation importances\n",
        "print(perm_importances)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_76a9ba08(cell):
    """SHAP values - replace make_regression"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import shap\n",
        "from sklearn.ensemble import RandomForestRegressor\n",
        "\n",
        "# Generate a synthetic dataset for regression\n",
        "X, y = dl.make_dataset('synth_regression')\n",
        "info = dl.get_dataset_info('synth_regression')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit a random forest model\n",
        "rf = RandomForestRegressor(random_state=dl.RANDOM_STATE)\n",
        "rf.fit(X, y)\n",
        "\n",
        "# Compute the SHAP values for the first instance in the dataset\n",
        "explainer = shap.Explainer(rf, X[0])\n",
        "shap_values = explainer.shap_values()\n",
        "\n",
        "# Print the SHAP values\n",
        "print(shap_values)\n",
        "\n",
        "# Plot the summary plot\n",
        "shap.summary_plot(shap_values)\n",
        "\n",
        "# Plot the dependence plot\n",
        "shap.dependence_plot(\"Feature 0\", shap_values, X)\n",
        "\n",
        "# Plot the force plot\n",
        "shap.force_plot(explainer.expected_value, shap_values[0], X[0])"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_db20301b(cell):
    """Partial dependence plots - replace make_regression"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "from sklearn.ensemble import RandomForestRegressor\n",
        "from sklearn.inspection import plot_partial_dependence\n",
        "\n",
        "# Generate a synthetic dataset for regression\n",
        "X, y = dl.make_dataset('synth_regression')\n",
        "info = dl.get_dataset_info('synth_regression')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit a random forest model\n",
        "rf = RandomForestRegressor(random_state=dl.RANDOM_STATE)\n",
        "rf.fit(X, y)\n",
        "\n",
        "# Generate PDP for feature 0\n",
        "plot_partial_dependence(rf, X, [0], feature_names=['Feature 0'])"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_02a725ac(cell):
    """LIME - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "from lime import lime_tabular\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "# Generate a synthetic dataset for classification\n",
        "X, y = dl.make_dataset('synth_classification_small')\n",
        "info = dl.get_dataset_info('synth_classification_small')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit a random forest model\n",
        "rf = RandomForestClassifier(random_state=dl.RANDOM_STATE)\n",
        "rf.fit(X, y)\n",
        "\n",
        "# Create an explainer object\n",
        "explainer = lime_tabular.LimeTabularExplainer(X, feature_names=feature_names, class_names=['Class 0', 'Class 1'])\n",
        "\n",
        "# Explain a prediction\n",
        "instance = X[0]\n",
        "exp = explainer.explain_instance(instance, rf.predict_proba, num_features=5)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_9b02e54d(cell):
    """eli5 - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import eli5\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "# Generate a synthetic dataset for classification\n",
        "X, y = dl.make_dataset('synth_classification_small')\n",
        "info = dl.get_dataset_info('synth_classification_small')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Fit a random forest model\n",
        "rf = RandomForestClassifier(random_state=dl.RANDOM_STATE)\n",
        "rf.fit(X, y)\n",
        "\n",
        "# Explain a prediction\n",
        "instance = X[0]\n",
        "exp = eli5.explain_prediction(rf, instance)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_61ea35ce(cell):
    """filter visualization - replace make_moons"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "from sklearn.neural_network import MLPClassifier\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "# Generate synthetic data\n",
        "X, y = dl.make_dataset('synth_moons')\n",
        "info = dl.get_dataset_info('synth_moons')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Create a multi-layer perceptron classifier\n",
        "clf = MLPClassifier(hidden_layer_sizes=(50,), max_iter=10, alpha=1e-4,\n",
        "                    solver='sgd', verbose=10, tol=1e-4, random_state=1,\n",
        "                    learning_rate_init=.01)\n",
        "\n",
        "# Fit the classifier to the data\n",
        "clf.fit(X, y)\n",
        "\n",
        "# Plot the filters\n",
        "fig, axes = plt.subplots(4, 4)\n",
        "vmin, vmax = clf.coefs_[0].min(), clf.coefs_[0].max()\n",
        "for coef, ax in zip(clf.coefs_[0].T, axes.ravel()):\n",
        "    ax.matshow(coef.reshape(2, 2), cmap=plt.cm.gray, vmin=.5 * vmin,\n",
        "               vmax=.5 * vmax)\n",
        "    ax.set_xticks(())\n",
        "    ax.set_yticks(())\n",
        "\n",
        "plt.show()"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_a5162bad(cell):
    """Simplifying the Model - replace make_classification"""
    new_source = [
        "# import the required libraries\n",
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "\n",
        "# generate data\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# fit a logistic regression model\n",
        "clf = LogisticRegression(penalty='l1', solver='saga', tol=0.1)\n",
        "clf.fit(X, y)\n",
        "\n",
        "# predict on test set\n",
        "y_pred = clf.predict(X)\n",
        "\n",
        "# calculate accuracy\n",
        "acc = ms.accuracy(y, y_pred)\n",
        "\n",
        "# prune the model by removing the weights with the lowest absolute values\n",
        "clf.coef_[clf.coef_ < 1e-4] = 0\n",
        "\n",
        "# predict on test set\n",
        "y_pred_pruned = clf.predict(X)\n",
        "\n",
        "# calculate accuracy\n",
        "acc_pruned = ms.accuracy(y, y_pred_pruned)\n",
        "\n",
        "print(\"Accuracy before pruning: \", acc)\n",
        "print(\"Accuracy after pruning: \", acc_pruned)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_f2f30c75(cell):
    """Model Comparison - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.tree import DecisionTreeClassifier\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "\n",
        "# Set seed value\n",
        "np.random.seed(dl.RANDOM_STATE)\n",
        "\n",
        "# Generate random dataset\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split dataset into training and testing sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.3, task=\"classification\")\n",
        "\n",
        "# Create and train models\n",
        "logistic_model = LogisticRegression()\n",
        "logistic_model.fit(X_train, y_train)\n",
        "\n",
        "tree_model = DecisionTreeClassifier()\n",
        "tree_model.fit(X_train, y_train)\n",
        "\n",
        "forest_model = RandomForestClassifier()\n",
        "forest_model.fit(X_train, y_train)\n",
        "\n",
        "# Make predictions on testing set\n",
        "logistic_preds = logistic_model.predict(X_test)\n",
        "tree_preds = tree_model.predict(X_test)\n",
        "forest_preds = forest_model.predict(X_test)\n",
        "\n",
        "# Evaluate models using accuracy score\n",
        "logistic_acc = ms.accuracy(y_test, logistic_preds)\n",
        "tree_acc = ms.accuracy(y_test, tree_preds)\n",
        "forest_acc = ms.accuracy(y_test, forest_preds)\n",
        "\n",
        "# Print accuracy scores for each model\n",
        "print(\"Logistic Regression Accuracy:\", logistic_acc)\n",
        "print(\"Decision Tree Accuracy:\", tree_acc)\n",
        "print(\"Random Forest Accuracy:\", forest_acc)"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_3727e0bf(cell):
    """Learning Curves - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "from sklearn.tree import DecisionTreeClassifier\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "# Set seed value\n",
        "np.random.seed(dl.RANDOM_STATE)\n",
        "\n",
        "# Generate random dataset\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Create the decision tree classifier\n",
        "dt = DecisionTreeClassifier()\n",
        "\n",
        "# Generate the learning curve data\n",
        "train_sizes, train_scores, test_scores = ms.learning_curve_data(dt, X, y, task=\"classification\")\n",
        "\n",
        "# Compute the mean and standard deviation of the training and testing scores\n",
        "train_mean = np.mean(train_scores, axis=1)\n",
        "train_std = np.std(train_scores, axis=1)\n",
        "test_mean = np.mean(test_scores, axis=1)\n",
        "test_std = np.std(test_scores, axis=1)\n",
        "\n",
        "# Plot the learning curve\n",
        "plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training Score')\n",
        "plt.plot(train_sizes, test_mean, 'o-', color='g', label='Validation Score')\n",
        "plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')\n",
        "plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='g')\n",
        "plt.xlabel('Training Size')\n",
        "plt.ylabel('Score')\n",
        "plt.legend(loc='best')\n",
        "plt.show()"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_7147a1ea(cell):
    """ROC Curves - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.metrics import roc_curve, roc_auc_score\n",
        "import matplotlib.pyplot as plt\n",
        "import numpy as np\n",
        "\n",
        "# Create a random binary classification dataset\n",
        "np.random.seed(dl.RANDOM_STATE)\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split the data into train and test sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.2, task=\"classification\")\n",
        "\n",
        "# Train a logistic regression model on the training set\n",
        "model = LogisticRegression()\n",
        "model.fit(X_train, y_train)\n",
        "\n",
        "# Predict the probabilities of class 1 on the test set\n",
        "y_prob = model.predict_proba(X_test)[:, 1]\n",
        "\n",
        "# Calculate the false positive rate (FPR) and true positive rate (TPR) for different thresholds\n",
        "fpr, tpr, thresholds = roc_curve(y_test, y_prob)\n",
        "\n",
        "# Calculate the area under the ROC curve (AUC)\n",
        "auc = roc_auc_score(y_test, y_prob)\n",
        "\n",
        "# Plot the ROC curve\n",
        "plt.plot(fpr, tpr, label=f'ROC curve (AUC={auc:.2f})')\n",
        "plt.plot([0, 1], [0, 1], linestyle='--', label='Random guess')\n",
        "plt.xlabel('False Positive Rate')\n",
        "plt.ylabel('True Positive Rate')\n",
        "plt.title('Receiver Operating Characteristic (ROC) curve')\n",
        "plt.legend()\n",
        "plt.show()"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_cb4af20f(cell):
    """Precision-Recall Curves - replace make_classification"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "from sklearn.linear_model import LogisticRegression\n",
        "from sklearn.metrics import precision_recall_curve\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "# generate random data\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# split into train and test sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.2, task=\"classification\")\n",
        "\n",
        "# fit a logistic regression model\n",
        "lr = LogisticRegression()\n",
        "lr.fit(X_train, y_train)\n",
        "\n",
        "# predict probabilities on test set\n",
        "probs = lr.predict_proba(X_test)[:, 1]\n",
        "\n",
        "# calculate precision-recall curve\n",
        "precision, recall, thresholds = precision_recall_curve(y_test, probs)\n",
        "\n",
        "# plot precision-recall curve\n",
        "plt.plot(recall, precision)\n",
        "plt.xlabel('Recall')\n",
        "plt.ylabel('Precision')\n",
        "plt.title('Precision-Recall Curve')\n",
        "plt.show()"
    ]
    cell['source'] = new_source
    return cell

def modify_cell_11986cb9(cell):
    """Model Persistence Pickle - replace make_classification"""
    new_source = [
        "import model_split as ms",
        "import data_loader as dl",
        "import random",
        "from model_utils import train_and_save_model, load_model, predict, RANDOM_STATE",
        "from sklearn.ensemble import RandomForestClassifier",
        "",
        "# Set the random seed for reproducibility",
        "random.seed(RANDOM_STATE)",
        "",
        "# Generate a random classification dataset",
        "X, y = dl.make_dataset('synth_classification')",
        "info = dl.get_dataset_info('synth_classification')",
        "feature_names = info.feature_columns",
        "target_name = info.target_columns[0]",
        "task_type = info.task_type.value",
        "print(f\"Feature names: {feature_names}\")",
        "print(f\"Target name: {target_name}\")",
        "print(f\"Task type: {task_type}\")",
        "",
        "# Split the data into training and testing sets",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.2, task=\"classification\")",
        "",
        "# Train and save the model using model_utils (with automatic metadata)",
        "clf, metadata, scores = train_and_save_model(",
        "    model=RandomForestClassifier(n_estimators=100, random_state=dl.RANDOM_STATE),",
        "    X_train=X_train,",
        "    y_train=y_train,",
        "    save_path=\"model.pkl\",",
        "    X_test=X_test,",
        "    y_test=y_test,",
        "    feature_names=feature_names,",
        "    target_name=target_name,",
        "    additional_metadata={",
        "        \"chapter\": \"Chapter 7\",",
        "        \"section\": \"7.15 Model Persistence\",",
        "        \"notebook_source\": \"CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb\",",
        "        \"task\": \"classification\",",
        "        \"data_source\": \"dl.make_dataset('synth_classification')\",",
        "    },",
        "    method=\"pickle\"",
        ")",
        "",
        "print(f\"Accuracy before saving the model: {scores['test_score']:.4f}\")",
        "",
        "# Load the model using model_utils (automatic version check)",
        "loaded_model, loaded_metadata = load_model(\"model.pkl\")",
        "",
        "# Use the loaded model to make predictions on new data (with feature validation)",
        "new_data = [[random.random() for i in range(10)] for j in range(5)]",
        "preds = predict(loaded_model, new_data, loaded_metadata)",
        "print(f\"Predictions: {preds}\")",
        "",
        "# Evaluate the model on the testing data",
        "y_pred = predict(loaded_model, X_test, loaded_metadata)",
        "acc = ms.accuracy(y_test, y_pred)",
        "print(f\"\\nAccuracy after saving and reloading the model: {acc:.4f}\")",
        "print(\"\\nWe can see the accuracy is same after reloading the model.\")",
        "print(f\"\\nModel metadata includes: sklearn_version={loaded_metadata['sklearn_version']}, n_features={loaded_metadata['n_features']}\")",
        ""
    ]
    cell['source'] = new_source
    return cell

def modify_cell_d2f5dc38(cell):
    """Model Persistence Joblib - replace make_classification"""
    new_source = [
        "import model_split as ms",
        "import data_loader as dl",
        "from model_utils import train_and_save_model, load_model, predict, RANDOM_STATE",
        "from sklearn.ensemble import RandomForestClassifier",
        "",
        "# Generate random dataset",
        "X, y = dl.make_dataset('synth_classification')",
        "info = dl.get_dataset_info('synth_classification')",
        "feature_names = info.feature_columns",
        "target_name = info.target_columns[0]",
        "task_type = info.task_type.value",
        "print(f\"Feature names: {feature_names}\")",
        "print(f\"Target name: {target_name}\")",
        "print(f\"Task type: {task_type}\")",
        "",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.2, task=\"classification\")",
        "",
        "# Train and save the model using model_utils",
        "clf, metadata, scores = train_and_save_model(",
        "    model=RandomForestClassifier(n_estimators=100, random_state=dl.RANDOM_STATE),",
        "    X_train=X_train,",
        "    y_train=y_train,",
        "    save_path=\"random_forest.joblib\",",
        "    X_test=X_test,",
        "    y_test=y_test,",
        "    feature_names=feature_names,",
        "    target_name=target_name,",
        "    additional_metadata={",
        "        \"chapter\": \"Chapter 7\",",
        "        \"section\": \"7.15 Model Persistence (Joblib)\",",
        "        \"notebook_source\": \"CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb\",",
        "        \"task\": \"classification\",",
        "        \"data_source\": \"dl.make_dataset('synth_classification')\",",
        "        \"description\": \"RandomForest saved via model_utils for version compatibility\",",
        "    },",
        "    method=\"joblib\"",
        ")",
        "",
        "print(f\"Accuracy before saving the model: {scores['test_score']:.4f}\")",
        "",
        "# Load the model using model_utils",
        "loaded_model, loaded_metadata = load_model(\"random_forest.joblib\")",
        "",
        "# Make predictions using the loaded model (with automatic feature validation)",
        "predictions_after_loading = predict(loaded_model, X_test, loaded_metadata)",
        "",
        "# Evaluate the accuracy of the loaded model",
        "accuracy = ms.accuracy(y_test, predictions_after_loading)",
        "print(f\"Accuracy after saving and reloading the model: {accuracy:.4f}\")",
        "print(f\"\\nSaved with sklearn version: {loaded_metadata['sklearn_version']}\")",
        "print(f\"Expected feature count: {loaded_metadata['n_features']}\")",
        ""
    ]
    cell['source'] = new_source
    return cell

def modify_cell_da8e3372(cell):
    """MLflow - replace np.random"""
    new_source = [
        "import model_split as ms\n",
        "import data_loader as dl\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "from sklearn.ensemble import RandomForestClassifier\n",
        "import mlflow\n",
        "import mlflow.sklearn\n",
        "\n",
        "# Generate random dataset\n",
        "np.random.seed(dl.RANDOM_STATE)\n",
        "X, y = dl.make_dataset('synth_classification')\n",
        "info = dl.get_dataset_info('synth_classification')\n",
        "feature_names = info.feature_columns\n",
        "target_name = info.target_columns[0]\n",
        "task_type = info.task_type.value\n",
        "print(f\"Feature names: {feature_names}\")\n",
        "print(f\"Target name: {target_name}\")\n",
        "print(f\"Task type: {task_type}\")\n",
        "\n",
        "# Split the data into training and testing sets\n",
        "X_train, X_test, y_train, y_test = ms.split_data(X, y, test_size=0.3, task=\"classification\")\n",
        "\n",
        "# Train a random forest classifier on the training data\n",
        "clf = RandomForestClassifier(n_estimators=100, random_state=dl.RANDOM_STATE)\n",
        "clf.fit(X_train, y_train)\n",
        "\n",
        "# Use mlflow to log the model parameters and metrics\n",
        "with mlflow.start_run():\n",
        "    # Log the model parameters\n",
        "    mlflow.log_param(\"n_estimators\", clf.n_estimators)\n",
        "    mlflow.log_param(\"random_state\", clf.random_state)\n",
        "\n",
        "    # Evaluate the model and log the metrics\n",
        "    y_pred = clf.predict(X_test)\n",
        "    accuracy = clf.score(X_test, y_test)\n",
        "    mlflow.log_metric(\"accuracy\", accuracy)\n",
        "\n",
        "    # Log the trained model as an artifact\n",
        "    mlflow.sklearn.log_model(clf, \"random_forest_model\")\n",
        "\n",
        "# Load the saved model and use it to make predictions\n",
        "loaded_model = mlflow.sklearn.load_model(\"random_forest_model\")\n",
        "y_pred = loaded_model.predict(X_test)"
    ]
    cell['source'] = new_source
    return cell

# Map of cell IDs to their modification functions
cell_modifiers = {
    'c364caf8': modify_cell_c364caf8,
    'b9bbecad': modify_cell_b9bbecad,
    '346feeef': modify_cell_346feeef,
    '613bcb43': modify_cell_613bcb43,
    '645bb332': modify_cell_645bb332,
    '68aef731': modify_cell_68aef731,
    'a98343f4': modify_cell_a98343f4,
    '131e0589': modify_cell_131e0589,
    '45d54b0f': modify_cell_45d54b0f,
    'f6fe7dfb': modify_cell_f6fe7dfb,
    '76a9ba08': modify_cell_76a9ba08,
    'db20301b': modify_cell_db20301b,
    '02a725ac': modify_cell_02a725ac,
    '9b02e54d': modify_cell_9b02e54d,
    '61ea35ce': modify_cell_61ea35ce,
    'a5162bad': modify_cell_a5162bad,
    'f2f30c75': modify_cell_f2f30c75,
    '3727e0bf': modify_cell_3727e0bf,
    '7147a1ea': modify_cell_7147a1ea,
    'cb4af20f': modify_cell_cb4af20f,
    '11986cb9': modify_cell_11986cb9,
    'd2f5dc38': modify_cell_d2f5dc38,
    'da8e3372': modify_cell_da8e3372,
}

# Apply modifications
modified_count = 0
for cell_id, modifier_func in cell_modifiers.items():
    idx, cell = find_cell_by_id(nb['cells'], cell_id)
    if cell is not None:
        nb['cells'][idx] = modifier_func(cell)
        modified_count += 1
        print(f"Modified cell: {cell_id}")
    else:
        print(f"WARNING: Cell {cell_id} not found!")

print(f"\nTotal cells modified: {modified_count}")

# Save the modified notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Notebook saved to: {notebook_path}")
