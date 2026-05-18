import json

# 读取notebook文件
with open('CHAPTER 4 SUPERVISED LEARNING .ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. 修改cell id "1a4dd337"
for cell in nb['cells']:
    if cell.get('id') == '1a4dd337':
        print("找到cell 1a4dd337")
        new_source = [
            "import numpy as np\n",
            "from sklearn.linear_model import LinearRegression\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X, y = dl.make_dataset('synth_simple_reg')\n",
            "info = dl.get_dataset_info('synth_simple_reg')\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# split data into training and testing sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
            "\n",
            "\n",
            "# fit simple linear regression model\n",
            "model_slr = LinearRegression()\n",
            "model_slr.fit(X[:,0].reshape(-1, 1), y)\n",
            "\n",
            "# predict using simple linear regression model\n",
            "y_pred_slr = model_slr.predict(X[:,0].reshape(-1, 1))\n",
            "\n",
            "# print coefficients and intercept for simple linear regression model\n",
            "print(\"Simple Linear Regression Coefficients: \", model_slr.coef_)\n",
            "print(\"Simple Linear Regression Intercept: \", model_slr.intercept_)\n",
            "\n",
            "# fit multiple linear regression model\n",
            "model_mlr = LinearRegression()\n",
            "model_mlr.fit(X, y)\n",
            "\n",
            "# predict using multiple linear regression model\n",
            "y_pred_mlr = model_mlr.predict(X)\n",
            "\n",
            "# print coefficients and intercept for multiple linear regression model\n",
            "print(\"Multiple Linear Regression Coefficients: \", model_mlr.coef_)\n",
            "print(\"Multiple Linear Regression Intercept: \", model_mlr.intercept_)\n",
            "\n",
            "# check the accuracy of the model\n",
            "score = model_slr.score(X_test, y_test)\n",
            "print(\"Accuracy:\", score)\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 2. 修改cell id "354cfbc0"
for cell in nb['cells']:
    if cell.get('id') == '354cfbc0':
        print("找到cell 354cfbc0")
        new_source = [
            "# Import required libraries\n",
            "import numpy as np\n",
            "from sklearn.linear_model import LinearRegression\n",
            "from sklearn.model_selection import train_test_split\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X, y = dl.make_dataset('synth_savings')\n",
            "info = dl.get_dataset_info('synth_savings')\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# Split dataset into train and test sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
            "\n",
            "# Create a Linear Regression model\n",
            "model = LinearRegression()\n",
            "\n",
            "# Fit the model on training data\n",
            "model.fit(X_train, y_train)\n",
            "\n",
            "# Predict the savings using the test set\n",
            "y_pred = model.predict(X_test)\n",
            "\n",
            "# Print model coefficients and intercept\n",
            "print('Coefficients:', model.coef_)\n",
            "print('Intercept:', model.intercept_)\n",
            "\n",
            "# Print model performance metrics\n",
            "from sklearn.metrics import mean_squared_error, r2_score\n",
            "print('Mean squared error: %.2f' % mean_squared_error(y_test, y_pred))\n",
            "print('R2 score: %.2f' % r2_score(y_test, y_pred))\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 3. 修改cell id "9ab19b8f"
for cell in nb['cells']:
    if cell.get('id') == '9ab19b8f':
        print("找到cell 9ab19b8f")
        new_source = [
            "import numpy as np\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.model_selection import train_test_split\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X, y = dl.make_dataset('synth_classification_small')\n",
            "info = dl.get_dataset_info('synth_classification_small')\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# Split data into training and testing sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Create logistic regression model\n",
            "model = LogisticRegression()\n",
            "\n",
            "# Train the model using the training data\n",
            "model.fit(X_train, y_train)\n",
            "\n",
            "# Make predictions on the test data\n",
            "y_pred = model.predict(X_test)\n",
            "\n",
            "# Print the accuracy of the model\n",
            "print(\"Accuracy:\", model.score(X_test, y_test))\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 4. 修改cell id "9d73224f"
for cell in nb['cells']:
    if cell.get('id') == '9d73224f':
        print("找到cell 9d73224f")
        new_source = [
            "# Import necessary libraries\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "from sklearn.tree import DecisionTreeClassifier, plot_tree\n",
            "from sklearn.model_selection import train_test_split\n",
            "import matplotlib.pyplot as plt\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X_df, y_series = dl.make_dataset('synth_health', as_dataframe=True)\n",
            "info = dl.get_dataset_info('synth_health')\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# Split the dataset into training and testing sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X_df, y_series, test_size=0.2, random_state=42, stratify=y_series)\n",
            "\n",
            "# Create a decision tree classifier\n",
            "tree = DecisionTreeClassifier(max_depth=3)\n",
            "\n",
            "# Fit the model on the training data\n",
            "tree.fit(X_train, y_train)\n",
            "\n",
            "# Make predictions on the testing data\n",
            "y_pred = tree.predict(X_test)\n",
            "\n",
            "# Print the accuracy score\n",
            "print(\"Accuracy:\", np.mean(y_pred == y_test))\n",
            "\n",
            "# # Visualize the decision tree\n",
            "# fig, ax = plt.subplots(figsize=(12, 8))\n",
            "# plot_tree(tree, filled=True, feature_names=['Height', 'Weight', 'Age', 'Gender'], class_names=['bed', 'good'], ax=ax)\n",
            "# plt.show()\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 5. 修改cell id "15d864ab" (make_classification)
for cell in nb['cells']:
    if cell.get('id') == '15d864ab':
        print("找到cell 15d864ab")
        new_source = [
            "# Import necessary libraries\n",
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "import matplotlib.pyplot as plt\n",
            "from sklearn.metrics import confusion_matrix\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X, y = dl.make_dataset('synth_classification')\n",
            "info = dl.get_dataset_info('synth_classification')\n",
            "feature_names = info.feature_columns\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# Split the dataset into training and testing sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Create the Random Forest model with 100 trees\n",
            "rf = RandomForestClassifier(n_estimators=100, random_state=42)\n",
            "\n",
            "# Fit the model to the training data\n",
            "rf.fit(X_train, y_train)\n",
            "\n",
            "# Predict the target variable for the testing data\n",
            "y_pred = rf.predict(X_test)\n",
            "\n",
            "# Print the confusion matrix\n",
            "cm = confusion_matrix(y_test, y_pred)\n",
            "print(cm)\n",
            "\n",
            "# Plot the confusion matrix\n",
            "plt.imshow(cm, cmap='binary')\n",
            "plt.xlabel('Predicted')\n",
            "plt.ylabel('True')\n",
            "plt.show()\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 6. 修改cell id "7e6d37a8"
for cell in nb['cells']:
    if cell.get('id') == '7e6d37a8':
        print("找到cell 7e6d37a8")
        new_source = [
            "import numpy as np\n",
            "import pandas as pd\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.metrics import accuracy_score, confusion_matrix\n",
            "from sklearn.model_selection import train_test_split\n",
            "import matplotlib.pyplot as plt\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X_df, y_series = dl.make_dataset('synth_gender', as_dataframe=True)\n",
            "info = dl.get_dataset_info('synth_gender')\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# Define the dependent and independent variables\n",
            "X = X_df\n",
            "y = y_series\n",
            "\n",
            "# Split the dataset into training and testing sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Instantiate a Random Forest classifier with 100 trees\n",
            "rfc = RandomForestClassifier(n_estimators=100)\n",
            "\n",
            "# Fit the model to the training data\n",
            "rfc.fit(X_train, y_train)\n",
            "\n",
            "# Use the model to make predictions on the testing data\n",
            "y_pred = rfc.predict(X_test)\n",
            "\n",
            "# Evaluate the model's accuracy\n",
            "accuracy = accuracy_score(y_test, y_pred)\n",
            "print(\"Accuracy:\", accuracy)\n",
            "\n",
            "# Create a confusion matrix to visualize the performance of the model\n",
            "cm = confusion_matrix(y_test, y_pred)\n",
            "\n",
            "# Print the confusion matrix\n",
            "print(cm)\n",
            "plt.imshow(cm, cmap=plt.cm.Blues)\n",
            "plt.colorbar()\n",
            "plt.xticks([0, 1])\n",
            "plt.yticks([0, 1])\n",
            "plt.xlabel('Predicted label')\n",
            "plt.ylabel('True label')\n",
            "plt.title('Confusion matrix')\n",
            "plt.show()\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 7. 修改cell id "860c6207" (make_blobs)
for cell in nb['cells']:
    if cell.get('id') == '860c6207':
        print("找到cell 860c6207")
        new_source = [
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "from sklearn import svm\n",
            "from sklearn.model_selection import train_test_split\n",
            "import data_loader as dl\n",
            "\n",
            "# 加载合成数据集\n",
            "X, y = dl.make_dataset('synth_blobs')\n",
            "info = dl.get_dataset_info('synth_blobs')\n",
            "print(f'Feature names: {info.feature_columns}')\n",
            "print(f'Target name: {info.target_columns}')\n",
            "print(f'Task type: {info.task_type.value}')\n",
            "\n",
            "# Split dataset into train and test sets\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Define SVM model\n",
            "model = svm.SVC(kernel='linear', C=1.0)\n",
            "\n",
            "# Fit SVM model on training data\n",
            "model.fit(X_train, y_train)\n",
            "\n",
            "# Predict on test data\n",
            "y_pred = model.predict(X_test)\n",
            "\n",
            "# Plot data points and decision boundary\n",
            "plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm')\n",
            "plt.xlim(-10, 10)\n",
            "plt.ylim(-10, 10)\n",
            "\n",
            "# Create a meshgrid to plot the decision boundary\n",
            "xx, yy = np.meshgrid(np.arange(-10, 10, 0.1), np.arange(-10, 10, 0.1))\n",
            "Z = model.predict(np.c_[xx.ravel(), yy.ravel()])\n",
            "Z = Z.reshape(xx.shape)\n",
            "\n",
            "# Plot decision boundary\n",
            "plt.contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')\n",
            "plt.show()\n"
        ]
        cell['source'] = new_source
        cell['outputs'] = []
        cell['execution_count'] = None
        break

# 保存修改
with open('CHAPTER 4 SUPERVISED LEARNING .ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("所有cell修改完成！")
