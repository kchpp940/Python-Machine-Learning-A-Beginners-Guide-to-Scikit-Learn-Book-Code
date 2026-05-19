# 🐍 Python Machine Learning: A Beginner's Guide to Scikit-Learn 📚

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**📖 Official Code Repository for "Python Machine Learning: A Beginner's Guide to Scikit-Learn"**

*Master Machine Learning with hands-on examples and real-world projects*

[📚 Get the Book](https://www.amazon.com/dp/B0BXFS9QGN) • [🚀 Quick Start](#-quick-start) • [📖 Chapters](#-chapter-overview) • [💻 Setup](#-installation--setup)

</div>

---

## 🌟 About This Repository

Welcome to the **official companion repository** for "*Python Machine Learning: A Beginner's Guide to Scikit-Learn*" by **Rajender Kumar**. This repository contains all the **interactive code examples**, **datasets**, and **practical exercises** featured in the book.

### 🎯 What You'll Learn

```mermaid
graph TD
    A[🔰 ML Fundamentals] --> B[📊 Data Preprocessing]
    B --> C[🤖 Supervised Learning]
    C --> D[🧠 Unsupervised Learning]
    D --> E[🔍 Model Evaluation]
    E --> F[⚡ Advanced Techniques]
    F --> G[🚀 Real-World Projects]
    
    C --> C1[📈 Regression]
    C --> C2[🎯 Classification]
    
    D --> D1[📊 Clustering]
    D --> D2[🔍 Dimensionality Reduction]
    
    E --> E1[📏 Metrics]
    E --> E2[✅ Cross-Validation]
    
    F --> F1[🌳 Ensemble Methods]
    F --> F2[⚙️ Hyperparameter Tuning]
```

---

## 📖 About the Book

<div align="center">
<img src="https://github.com/JambaAcademy/Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code/blob/main/DATA/book_1.png" alt="Book Cover" width="800"/>
</div>

**"Python Machine Learning: A Beginner's Guide to Scikit-Learn"** is your gateway to the exciting world of machine learning. This comprehensive guide transforms complex ML concepts into digestible, practical knowledge through:

### 🌟 Key Features

| Feature | Description |
|---------|-------------|
| 🎓 **Beginner-Friendly** | Step-by-step explanations with no prior ML experience required |
| 🛠️ **Hands-On Approach** | Learn by doing with real datasets and practical examples |
| 📊 **Scikit-Learn Focus** | Master the most popular ML library in Python |
| 🔬 **Real-World Projects** | Apply your knowledge to solve actual business problems |
| 📈 **Progressive Learning** | Build knowledge systematically from basics to advanced topics |

---

## 🗂️ Repository Structure

```
📁 Python-Machine-Learning-Scikit-Learn/
├── 📓 Notebooks
│   ├── CHAPTER 2 PYTHON A BEGINNER S OVERVIEW .ipynb
│   ├── CHAPTER 3 DATA PREPARATION .ipynb
│   ├── CHAPTER 4 SUPERVISED LEARNING .ipynb
│   ├── CHAPTER 5 UNSUPERVISED LEARNING.ipynb
│   ├── CHAPTER 6 DEEP LEARNING.ipynb
│   ├── CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb
│   └── CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb
│
├── 🛠️ Tools & Utilities
│   ├── run_notebooks.py              # Unified notebook execution entry point
│   └── setup_utils.py                # Setup utilities and dependency checking
│
├── 📦 Requirements (per chapter)
│   ├── requirements-chapter3.txt
│   ├── requirements-chapter4.txt
│   ├── requirements-chapter5.txt
│   ├── requirements-chapter6.txt
│   ├── requirements-chapter7.txt
│   └── requirements-chapter8.txt
│
├── 📊 Data
│   └── DATA/
│       ├── example_data.csv
│       ├── example_missing_data.csv
│       └── house-prices.csv
│
├── 📖 Documentation
│   ├── README.md
│   └── requirement.txt               # Legacy requirements file
│
└── 💾 Saved Models
    ├── model.pkl
    ├── random_forest.joblib
    ├── ch7_random_forest.pkl
    └── model_split.py
```

## 📦 Source Code Package Structure

The `src/` directory contains a well-organized Python package with the following modules:

```
src/
├── config.py              # Global configuration, paths, and constants
├── data/                  # Data loading and preprocessing
│   ├── __init__.py
│   ├── loader.py          # Dataset loading (synthetic + CSV)
│   └── chapter3.py        # Chapter 3 specific data utilities
├── models/                # Model training, saving, and optimization
│   ├── __init__.py
│   ├── workflow.py        # Unified training/evaluation workflow
│   ├── service.py         # ModelService for experiment tracking
│   ├── utils.py           # Model save/load helpers
│   ├── prediction.py      # Prediction service with result types
│   ├── optimizer.py       # Grid/Random search, cross-validation
│   └── pipeline.py        # Pipeline builders for preprocessing
├── clustering/            # Clustering algorithms and utilities
│   ├── __init__.py
│   └── utils.py           # Data generators and clustering runner
├── evaluation/            # Model evaluation metrics
│   ├── __init__.py
│   └── metrics.py         # Classification/regression metric calculators
├── deep_learning/         # Neural network utilities
│   ├── __init__.py
│   └── utils.py           # Activation functions, simple NN implementation
└── utils/                 # Common utilities (re-exports config)
    └── __init__.py
```

### Module Responsibilities

| Module | Responsibility | Key Exports |
|--------|----------------|-------------|
| **`src.config`** | Global paths, constants, directory management | `RANDOM_STATE`, `DATA_DIR`, `MODELS_DIR`, path helpers |
| **`src.data`** | Dataset loading, synthetic data generation | `Dataset`, `load()`, `list_datasets()`, `load_house_prices()` |
| **`src.models`** | Model training, saving, optimization, pipelines | `model_workflow()`, `ModelService`, `grid_search()`, `build_pipeline()` |
| **`src.clustering`** | Clustering data generators and execution | `generate_blobs()`, `run_clustering()`, `ClusteringResult` |
| **`src.evaluation`** | Model evaluation metrics and comparison | `calculate_classification_metrics()`, `compare_models()` |
| **`src.deep_learning`** | Neural network building blocks | `NeuralNetwork`, `sigmoid()`, `relu()`, loss functions |

### Usage Examples

```python
# Unified import (recommended)
import src as ml
from src import model_workflow, ModelService, run_clustering

# Or import from specific submodules
from src.data import load_dataset
from src.models import grid_search
from src.clustering import generate_blobs
```

### Backward Compatibility

> **Note**: The `legacy/` directory contains modules solely for backward compatibility with existing user code. They are **not recommended** for new notebooks or code. All notebooks in this repository have been updated to use the new package structure.

| Legacy Module | New Package | Migration Path |
|---------------|-------------|----------------|
| `legacy.chapter3_data` | `src.data` | Replace `import chapter3_data as cd` with `from src import data as cd` |
| `legacy.clustering_utils` | `src.clustering` | Replace `from src.clustering_utils import` with `from src.clustering import` |
| `legacy.model_workflow` | `src.models` | Replace `from src.model_workflow import` with `from src.models import` |
| `legacy.model_service` | `src.models` | Replace `from src.model_service import` with `from src.models import` |
| `legacy.data_loader` | `src.data` | Replace `from src.data_loader import` with `from src.data import` |
| `legacy.model_utils` | `src.models` | Replace `from src.model_utils import` with `from src.models import` |
| `legacy.prediction_service` | `src.models` | Replace `from src.prediction_service import` with `from src.models import` |
| `legacy.deep_learning_utils` | `src.deep_learning` | Replace `from src.deep_learning_utils import` with `from src.deep_learning import` |
| `legacy.model_split` | `src.models.split` | Replace `import model_split as ms` with `from src.models import split as ms` |

These legacy modules may be removed in a future version.

---

## 📚 Chapter Overview

### 🔰 Chapter 1: Introduction to Machine Learning
- 🌟 What is Machine Learning?
- 🧠 Types of Machine Learning
- 🐍 Python Environment Setup
- 📊 Introduction to Scikit-Learn

### 📊 Chapter 2: Data Preprocessing
- 🧹 Data Cleaning Techniques
- 🔧 Feature Engineering
- 📏 Data Scaling and Normalization
- 🎯 Handling Missing Values

### 🤖 Chapter 3: Supervised Learning
- 📈 **Regression Algorithms**
  - Linear Regression
  - Polynomial Regression
  - Ridge & Lasso Regression
- 🎯 **Classification Algorithms**
  - Logistic Regression
  - Decision Trees
  - Random Forest
  - Support Vector Machines

### 🧠 Chapter 4: Unsupervised Learning
- 📊 **Clustering**
  - K-Means Clustering
  - Hierarchical Clustering
  - DBSCAN
- 🔍 **Dimensionality Reduction**
  - Principal Component Analysis (PCA)
  - t-SNE

### ⚡ Chapter 5: Advanced Topics
- 🌳 Ensemble Methods
- ⚙️ Hyperparameter Tuning
- 🔄 Cross-Validation
- 🛠️ Pipeline Creation

### 🚀 Chapter 6: Real-World Projects
- 🏠 House Price Prediction
- � Customer Segmentation
- � Sentiment Analysis

---

## 🛠️ Installation & Setup

### 📋 Prerequisites

Make sure you have **Python 3.8+** installed on your system.

### 🚀 Unified Execution (Recommended)

We provide a **single unified entry point** that handles everything: dependency checking, data validation, and notebook execution.

#### 1️⃣ Clone & Setup
```bash
git clone https://github.com/JambaAcademy/Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code.git
cd Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code

# Create virtual environment (recommended)
python -m venv ml_env
source ml_env/bin/activate  # Windows: ml_env\Scripts\activate
```

#### 2️⃣ Check Environment
```bash
# List all chapters and their configurations
python run_notebooks.py --list

# Check ALL chapters (3-8) for missing dependencies
python run_notebooks.py --check --ch 3-8

# Check specific chapters
python run_notebooks.py --check --ch 3,4,5
```

#### 3️⃣ Install Dependencies
```bash
# Install dependencies for Chapter 6 (required for deep learning)
python run_notebooks.py --install 6

# Install all dependencies for Chapters 3-8
python run_notebooks.py --install 3-8

# Install including optional dependencies
python run_notebooks.py --install 3-8 --include-optional
```

#### 4️⃣ Run Notebooks
```bash
# Run all chapters sequentially
python run_notebooks.py

# Run specific chapters
python run_notebooks.py --ch 3       # Chapter 3 only
python run_notebooks.py --ch 3-5     # Chapters 3 to 5
python run_notebooks.py --ch 3,5,7   # Selected chapters

# Continue even if some notebooks fail
python run_notebooks.py --no-stop

# Specify output directory
python run_notebooks.py --output-dir ./my_results
```

### 📚 Chapter Configuration

Each chapter is fully configured with its notebook, dependencies, and data files:

| Chapter | Notebook | Requirements | Data Files |
|---------|----------|--------------|------------|
| **Chapter 3**: Data Preparation | [CHAPTER 3 DATA PREPARATION .ipynb](CHAPTER%203%20DATA%20PREPARATION%20.ipynb) | [requirements-chapter3.txt](requirements-chapter3.txt) | example_data.csv, example_missing_data.csv, house-prices.csv |
| **Chapter 4**: Supervised Learning | [CHAPTER 4 SUPERVISED LEARNING .ipynb](CHAPTER%204%20SUPERVISED%20LEARNING%20.ipynb) | [requirements-chapter4.txt](requirements-chapter4.txt) | example_data.csv, house-prices.csv |
| **Chapter 5**: Unsupervised Learning | [CHAPTER 5 UNSUPERVISED LEARNING.ipynb](CHAPTER%205%20UNSUPERVISED%20LEARNING.ipynb) | [requirements-chapter5.txt](requirements-chapter5.txt) | example_data.csv |
| **Chapter 6**: Deep Learning | [CHAPTER 6 DEEP LEARNING.ipynb](CHAPTER%206%20DEEP%20LEARNING.ipynb) | [requirements-chapter6.txt](requirements-chapter6.txt) | (uses built-in datasets) |
| **Chapter 7**: Model Selection & Evaluation | [CHAPTER 7 MODEL SELECTION AND EVALUATION .ipynb](CHAPTER%207%20MODEL%20SELECTION%20AND%20EVALUATION%20.ipynb) | [requirements-chapter7.txt](requirements-chapter7.txt) | example_data.csv, house-prices.csv |
| **Chapter 8**: Ensemble Learning | [CHAPTER 8 THE POWER OF COMBINING ENSEMBLE LEARNING METHODS.ipynb](CHAPTER%208%20THE%20POWER%20OF%20COMBINING%20ENSEMBLE%20LEARNING%20METHODS.ipynb) | [requirements-chapter8.txt](requirements-chapter8.txt) | example_data.csv, house-prices.csv |

### 💡 All Available Commands

```bash
python run_notebooks.py --help
```

| Command | Description |
|---------|-------------|
| `--list` | List all chapters with their configurations |
| `--check` | Check environment without executing |
| `--check --ch 3-8` | Check specific chapters |
| `--install 3` | Install dependencies for Chapter 3 |
| `--install 3-8` | Install dependencies for Chapters 3-8 |
| `--install all --include-optional` | Install everything |
| `--ch 3` | Run Chapter 3 only |
| `--ch 3-5` | Run Chapters 3 to 5 |
| `--no-stop` | Continue execution on failure |
| `--output-dir ./results` | Save outputs to custom directory |
| `--timeout 1200` | Set execution timeout (seconds) |

---

## 🎯 Learning Path

```mermaid
flowchart LR
    Start([🚀 Start Here]) --> Setup[⚙️ Environment Setup]
    Setup --> Basics[🔰 ML Basics]
    Basics --> Data[📊 Data Preprocessing]
    Data --> Supervised[🤖 Supervised Learning]
    Supervised --> Unsupervised[🧠 Unsupervised Learning]
    Unsupervised --> Advanced[⚡ Advanced Topics]
    Advanced --> Projects[🚀 Real Projects]
    Projects --> Expert([🎓 ML Expert])
    
    style Start fill:#4CAF50,stroke:#2E7D32,color:#fff
    style Expert fill:#FF9800,stroke:#F57C00,color:#fff
```

### 📅 Suggested Timeline

| Week | Focus Area | Time Investment |
|------|------------|----------------|
| **Week 1-2** | 🔰 Fundamentals & Setup | 5-7 hours/week |
| **Week 3-4** | 📊 Data Preprocessing | 6-8 hours/week |
| **Week 5-7** | 🤖 Supervised Learning | 8-10 hours/week |
| **Week 8-9** | 🧠 Unsupervised Learning | 6-8 hours/week |
| **Week 10-11** | ⚡ Advanced Techniques | 8-10 hours/week |
| **Week 12-14** | 🚀 Real-World Projects | 10-12 hours/week |

---

## 💡 Interactive Examples

Each chapter includes interactive Jupyter notebooks with:

- 📝 **Step-by-step explanations**
- 💻 **Runnable code examples**
- 📊 **Visualizations and plots**
- 🧪 **Hands-on exercises**
- 🎯 **Real-world applications**

### 🔥 Featured Projects

#### 🏠 Project 1: House Price Prediction
```python
# Predict house prices using regression techniques
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load and preprocess data
X_train, X_test, y_train, y_test = prepare_housing_data()

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Mean Absolute Error: ${mae:,.2f}")
```

#### 👥 Project 2: Customer Segmentation
```python
# Segment customers using K-Means clustering
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(customer_data)

# Apply K-Means
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Analyze segments
analyze_customer_segments(customer_data, clusters)
```

---

## 🤝 How to Use This Repository

### 🎯 For Beginners
1. Start with **Chapter 1** to understand ML fundamentals
2. Follow the chapters **sequentially**
3. Complete all **exercises** and **experiments**
4. Try **modifying the code** to see different results

### 🔥 For Experienced Developers
1. Jump to specific **topics of interest**
2. Use as a **reference guide**
3. Explore **advanced projects**
4. Contribute **improvements** or **new examples**

### 🏫 For Educators
1. Use notebooks as **teaching materials**
2. Assign **projects** to students
3. Customize **examples** for your curriculum
4. Fork and **adapt** for your needs

---

## 📊 Datasets Included

| Dataset | Description | Use Case | Size |
|---------|-------------|----------|------|
| 🏠 **Housing Prices** | Real estate data | Regression | 1,460 rows |
| 🛍️ **Customer Data** | E-commerce customers | Clustering | 2,000 rows |
| 🌸 **Iris Flowers** | Classic ML dataset | Classification | 150 rows |
| 📱 **Product Reviews** | Text sentiment data | NLP/Sentiment | 5,000 rows |
| 📈 **Stock Prices** | Financial time series | Time Series | 1,000+ rows |

---

## 🎓 Learning Outcomes

After completing this book and repository, you will be able to:

### 🔰 Fundamental Skills
- ✅ Understand core ML concepts and terminology
- ✅ Set up Python environment for ML projects
- ✅ Navigate and use Scikit-Learn effectively

### 📊 Data Skills
- ✅ Clean and preprocess real-world datasets
- ✅ Handle missing values and outliers
- ✅ Perform feature engineering and selection

### 🤖 Modeling Skills
- ✅ Build regression and classification models
- ✅ Apply clustering and dimensionality reduction
- ✅ Evaluate and improve model performance

### 🚀 Advanced Skills
- ✅ Create ML pipelines
- ✅ Tune hyperparameters systematically
- ✅ Deploy models for production use

---

## 🛟 Getting Help

### 💬 Community Support
- 📧 **Email**: support@jambaacademy.com
- 💻 **GitHub Issues**: [Report bugs or ask questions](https://github.com/JambaAcademy/Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code/issues)
- 🐦 **Twitter**: [@JambaAcademy](https://twitter.com/JambaAcademy)

### 📚 Additional Resources
- 📖 [Scikit-Learn Documentation](https://scikit-learn.org/)
- 🎓 [Python.org Tutorial](https://docs.python.org/3/tutorial/)
- 📊 [Pandas Documentation](https://pandas.pydata.org/docs/)
- 📈 [Matplotlib Gallery](https://matplotlib.org/stable/gallery/)

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

### 🛠️ Ways to Contribute
- 🐛 **Report bugs** or typos
- 💡 **Suggest improvements**
- 📝 **Add new examples**
- 🌐 **Translate content**
- 📖 **Improve documentation**

### 🔄 Contribution Process
1. 🍴 **Fork** the repository
2. 🌿 **Create** a feature branch
3. ✨ **Make** your changes
4. 🧪 **Test** your code
5. 📤 **Submit** a pull request

---

## 📜 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

```
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software...
```

---

## 🙏 Acknowledgments

### 👨‍🎓 Author
**Rajender Kumar** - *Machine Learning Engineer & Educator*
- 🌐 Website: [JambaAcademy.com](https://jambaacademy.com)
- 📧 Email: rajender@jambaacademy.com
- 🐦 Twitter: [@RajenderKumar](https://twitter.com/rajenderkumar)

### 🎉 Special Thanks
- 🧠 **Scikit-Learn Team** for the amazing library
- 🐍 **Python Community** for continuous support
- 📚 **Readers & Students** who make this journey worthwhile

---

## ⭐ Show Your Support

If this repository helped you learn machine learning, please:

1. ⭐ **Star** this repository
2. 🍴 **Fork** it for your own projects
3. 📱 **Share** with fellow learners
4. 📝 **Write a review** of the book

---

<div align="center">

### 🚀 Ready to Start Your ML Journey?

[📚 Get the Book](https://www.amazon.com/dp/B0BXFS9QGN) • [💻 Clone Repository](https://github.com/JambaAcademy/Python-Machine-Learning-A-Beginners-Guide-to-Scikit-Learn-Book-Code.git) • [🎓 Start Learning](#-quick-start)

**Happy Learning! 🎉**

---

*"The best way to learn machine learning is by doing. Let's build something amazing together!"*

</div>
