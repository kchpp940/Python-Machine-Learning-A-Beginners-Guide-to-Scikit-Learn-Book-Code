import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, Any, Optional

RANDOM_STATE = 42


# ============================================================
# Section 6.3: Backpropagation with Keras (Simple DNN Regression)
# ============================================================

def generate_regression_data(n_samples: int = 1000, n_features: int = 3,
                             noise: float = 2.0, random_state: int = RANDOM_STATE
                             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(random_state)
    X = np.random.rand(n_samples, n_features) * 10
    y = np.sum(X, axis=1) + np.random.randn(n_samples) * noise
    split = int(n_samples * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]
    return X_train, X_test, y_train, y_test


def build_simple_dnn(input_dim: int = 3, hidden_units: int = 10) -> Any:
    from tensorflow import keras
    model = keras.Sequential([
        keras.layers.Dense(hidden_units, input_dim=input_dim, activation='relu'),
        keras.layers.Dense(1, activation='linear')
    ])
    return model


def compile_simple_dnn(model: Any, optimizer: str = 'adam', loss: str = 'mse') -> Any:
    model.compile(optimizer=optimizer, loss=loss)
    return model


TRAIN_CONFIG_SIMPLE_DNN = {
    'epochs': 50,
    'batch_size': 32,
    'validation_split': 0.2,
    'verbose': 1
}


def train_simple_dnn(model: Any, X_train: np.ndarray, y_train: np.ndarray,
                     config: Optional[Dict] = None) -> Any:
    cfg = config or TRAIN_CONFIG_SIMPLE_DNN
    history = model.fit(X_train, y_train, **cfg)
    return history


def plot_training_history(history: Any, title: str = 'Model loss',
                          figsize: Tuple[int, int] = (10, 6)) -> None:
    plt.figure(figsize=figsize)
    if 'loss' in history.history:
        plt.plot(history.history['loss'], label='Train')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation')
    plt.title(title)
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.show()


def plot_accuracy_history(history: Any, title: str = 'Model accuracy',
                          figsize: Tuple[int, int] = (10, 6)) -> None:
    plt.figure(figsize=figsize)
    if 'accuracy' in history.history:
        plt.plot(history.history['accuracy'], label='Train')
    if 'val_accuracy' in history.history:
        plt.plot(history.history['val_accuracy'], label='Validation')
    plt.title(title)
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='upper left')
    plt.show()


def predict_regression_demo(model: Any, X_test: np.ndarray, y_test: np.ndarray,
                            n_samples: int = 5) -> None:
    y_pred = model.predict(X_test[:n_samples]).flatten()
    print("=== Regression Prediction Demo ===")
    print(f"{'Sample':>6}  {'True':>8}  {'Predicted':>10}  {'Error':>8}")
    print("-" * 45)
    for i in range(n_samples):
        error = abs(y_test[i] - y_pred[i])
        print(f"{i:>6}  {y_test[i]:>8.2f}  {y_pred[i]:>10.2f}  {error:>8.2f}")
    mse = np.mean((y_test[:n_samples] - y_pred) ** 2)
    print(f"\nMSE on {n_samples} samples: {mse:.4f}")


# ============================================================
# Section 6.3: Manual Backpropagation (without Keras)
# ============================================================

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    return sigmoid(x) * (1 - sigmoid(x))


def generate_classification_data(n_samples: int = 100, n_features: int = 2,
                                  random_state: int = RANDOM_STATE) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(random_state)
    X = np.random.rand(n_samples, n_features)
    y = np.array([1 if x[0] + x[1] > 1 else 0 for x in X])
    return X, y


def build_manual_nn(input_size: int = 2, hidden_size: int = 4, output_size: int = 1,
                    random_state: int = RANDOM_STATE) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(random_state)
    W1 = np.random.randn(input_size, hidden_size)
    W2 = np.random.randn(hidden_size, output_size)
    return W1, W2


TRAIN_CONFIG_MANUAL_NN = {
    'learning_rate': 0.1,
    'num_epochs': 1000,
    'print_interval': 100
}


def train_manual_nn(X: np.ndarray, y: np.ndarray, W1: np.ndarray, W2: np.ndarray,
                    config: Optional[Dict] = None) -> Tuple[np.ndarray, np.ndarray, list]:
    cfg = config or TRAIN_CONFIG_MANUAL_NN
    lr = cfg['learning_rate']
    num_epochs = cfg['num_epochs']
    print_interval = cfg['print_interval']

    losses = []
    for epoch in range(num_epochs):
        hidden_layer = sigmoid(np.dot(X, W1))
        y_pred = sigmoid(np.dot(hidden_layer, W2))

        error = y.reshape(-1, 1) - y_pred
        loss = np.mean(error ** 2)
        losses.append(loss)

        dW2 = hidden_layer.T.dot(error * sigmoid_derivative(y_pred))
        dW1 = X.T.dot((error * sigmoid_derivative(y_pred)).dot(W2.T) * sigmoid_derivative(hidden_layer))

        W2 += lr * dW2
        W1 += lr * dW1

        if (epoch + 1) % print_interval == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {loss:.4f}")

    return W1, W2, losses


def plot_manual_loss(losses: list, figsize: Tuple[int, int] = (10, 6)) -> None:
    plt.figure(figsize=figsize)
    plt.plot(losses)
    plt.title('Training Loss (Manual Backpropagation)')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.show()


def predict_manual_nn(X: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> np.ndarray:
    hidden_layer = sigmoid(np.dot(X, W1))
    y_pred = sigmoid(np.dot(hidden_layer, W2))
    return y_pred


def plot_decision_boundary(X: np.ndarray, y: np.ndarray, W1: np.ndarray, W2: np.ndarray,
                           title: str = 'Binary Classification with Backpropagation',
                           figsize: Tuple[int, int] = (10, 6)) -> None:
    x1 = np.linspace(0, 1, 100)
    x2 = np.linspace(0, 1, 100)
    xx1, xx2 = np.meshgrid(x1, x2)
    X_grid = np.c_[xx1.ravel(), xx2.ravel()]
    hidden_layer = sigmoid(np.dot(X_grid, W1))
    y_pred = sigmoid(np.dot(hidden_layer, W2))
    y_grid = y_pred.reshape(xx1.shape)

    plt.figure(figsize=figsize)
    plt.contourf(xx1, xx2, y_grid, cmap=plt.cm.coolwarm, alpha=0.8)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.show()


def predict_manual_demo(X: np.ndarray, y: np.ndarray, W1: np.ndarray, W2: np.ndarray,
                        n_samples: int = 5) -> None:
    indices = np.random.choice(len(X), n_samples, replace=False)
    X_sample = X[indices]
    y_sample = y[indices]
    y_pred = predict_manual_nn(X_sample, W1, W2).flatten()

    print("=== Manual NN Classification Demo ===")
    print(f"{'Sample':>6}  {'True':>6}  {'Predicted':>10}  {'Pred Class':>10}")
    print("-" * 50)
    for i, idx in enumerate(indices):
        pred_class = 1 if y_pred[i] >= 0.5 else 0
        print(f"{idx:>6}  {y_sample[i]:>6}  {y_pred[i]:>10.4f}  {pred_class:>10}")


# ============================================================
# Section 6.4: Convolutional Neural Networks (CNN) - CIFAR-10
# ============================================================

def load_cifar10_data(normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    from tensorflow.keras import datasets
    (train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
    if normalize:
        train_images = train_images / 255.0
        test_images = test_images / 255.0
    return train_images, test_images, train_labels, test_labels


def build_cifar10_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3),
                      num_classes: int = 10) -> Any:
    from tensorflow.keras import layers, models
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Conv2D(64, (3, 3), activation='relu'))
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation='relu'))
    model.add(layers.Dense(num_classes))
    return model


TRAIN_CONFIG_CIFAR10 = {
    'epochs': 10,
    'batch_size': 32,
    'verbose': 1
}


def compile_cifar10_cnn(model: Any, learning_rate: float = 0.001) -> Any:
    import tensorflow as tf
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    return model


def train_cifar10_cnn(model: Any, train_images: np.ndarray, train_labels: np.ndarray,
                      test_images: np.ndarray, test_labels: np.ndarray,
                      config: Optional[Dict] = None) -> Any:
    cfg = config or TRAIN_CONFIG_CIFAR10
    history = model.fit(train_images, train_labels,
                        validation_data=(test_images, test_labels),
                        **cfg)
    return history


def evaluate_cifar10(model: Any, test_images: np.ndarray, test_labels: np.ndarray) -> Tuple[float, float]:
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
    print(f'Test accuracy: {test_acc}')
    return test_loss, test_acc


CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']


def predict_cifar10_demo(model: Any, test_images: np.ndarray, test_labels: np.ndarray,
                         n_samples: int = 5, class_names: list = CIFAR10_CLASSES) -> None:
    indices = np.random.choice(len(test_images), n_samples, replace=False)
    X_sample = test_images[indices]
    y_sample = test_labels[indices].flatten()

    logits = model.predict(X_sample)
    y_pred = np.argmax(logits, axis=1)

    print("=== CIFAR-10 Prediction Demo ===")
    print(f"{'Sample':>6}  {'True':>12}  {'Predicted':>12}  {'Correct':>8}")
    print("-" * 55)
    for i, idx in enumerate(indices):
        true_class = class_names[y_sample[i]]
        pred_class = class_names[y_pred[i]]
        correct = "✓" if y_sample[i] == y_pred[i] else "✗"
        print(f"{idx:>6}  {true_class:>12}  {pred_class:>12}  {correct:>8}")


# ============================================================
# Section 6.4: CNN for Cat/Dog Classification
# ============================================================

def load_cifar10_catdog(normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from tensorflow import keras
    import numpy as np

    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    train_mask = np.any(y_train == [3, 5], axis=1)
    test_mask = np.any(y_test == [3, 5], axis=1)
    x_train, y_train = x_train[train_mask], y_train[train_mask]
    x_test, y_test = x_test[test_mask], y_test[test_mask]

    if normalize:
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0

    y_train = keras.utils.to_categorical(y_train == 3, num_classes=2)
    y_test = keras.utils.to_categorical(y_test == 3, num_classes=2)

    return x_train, x_test, y_train, y_test


def build_catdog_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3),
                     num_classes: int = 2) -> Any:
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def compile_catdog_cnn(model: Any, optimizer: str = 'adam',
                       loss: str = 'categorical_crossentropy') -> Any:
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    return model


TRAIN_CONFIG_CATDOG = {
    'epochs': 10,
    'batch_size': 32,
    'verbose': 1
}


def train_catdog_cnn(model: Any, x_train: np.ndarray, y_train: np.ndarray,
                     x_test: np.ndarray, y_test: np.ndarray,
                     config: Optional[Dict] = None) -> Any:
    cfg = config or TRAIN_CONFIG_CATDOG
    history = model.fit(x_train, y_train, validation_data=(x_test, y_test), **cfg)
    return history


def evaluate_catdog(model: Any, x_test: np.ndarray, y_test: np.ndarray) -> list:
    result = model.evaluate(x_test, y_test)
    return result


CATDOG_CLASSES = ['Dog', 'Cat']


def predict_catdog_demo(model: Any, x_test: np.ndarray, y_test: np.ndarray,
                        n_samples: int = 5, class_names: list = CATDOG_CLASSES) -> None:
    indices = np.random.choice(len(x_test), n_samples, replace=False)
    X_sample = x_test[indices]
    y_sample = np.argmax(y_test[indices], axis=1)

    y_pred_proba = model.predict(X_sample)
    y_pred = np.argmax(y_pred_proba, axis=1)

    print("=== Cat/Dog Classification Demo ===")
    print(f"{'Sample':>6}  {'True':>8}  {'Predicted':>10}  {'Prob(Cat)':>10}  {'Correct':>8}")
    print("-" * 65)
    for i, idx in enumerate(indices):
        true_class = class_names[y_sample[i]]
        pred_class = class_names[y_pred[i]]
        prob_cat = y_pred_proba[i, 1]
        correct = "✓" if y_sample[i] == y_pred[i] else "✗"
        print(f"{idx:>6}  {true_class:>8}  {pred_class:>10}  {prob_cat:>10.4f}  {correct:>8}")


# ============================================================
# Section 6.4: LSTM for IMDB Sentiment Analysis
# ============================================================

def load_imdb_data(num_words: int = 5000, max_review_length: int = 500,
                   random_state: int = RANDOM_STATE) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from keras.datasets import imdb
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    np.random.seed(random_state)
    (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=num_words)
    X_train = pad_sequences(X_train, maxlen=max_review_length)
    X_test = pad_sequences(X_test, maxlen=max_review_length)
    return X_train, X_test, y_train, y_test


def build_imdb_lstm(num_words: int = 5000, max_review_length: int = 500,
                    embedding_vector_length: int = 32, lstm_units: int = 100) -> Any:
    from keras.models import Sequential
    from keras.layers import Dense, LSTM, Embedding

    model = Sequential()
    model.add(Embedding(num_words, embedding_vector_length, input_length=max_review_length))
    model.add(LSTM(lstm_units))
    model.add(Dense(1, activation='sigmoid'))
    return model


def compile_imdb_lstm(model: Any, optimizer: str = 'adam',
                      loss: str = 'binary_crossentropy') -> Any:
    model.compile(loss=loss, optimizer=optimizer, metrics=['accuracy'])
    return model


TRAIN_CONFIG_IMDB = {
    'epochs': 3,
    'batch_size': 64,
    'verbose': 1
}


def train_imdb_lstm(model: Any, X_train: np.ndarray, y_train: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray,
                    config: Optional[Dict] = None) -> Any:
    cfg = config or TRAIN_CONFIG_IMDB
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), **cfg)
    return history


def evaluate_imdb(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
    scores = model.evaluate(X_test, y_test, verbose=0)
    print("Accuracy: %.2f%%" % (scores[1] * 100))
    return scores[0], scores[1]


def predict_imdb_demo(model: Any, X_test: np.ndarray, y_test: np.ndarray,
                      n_samples: int = 5) -> None:
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    X_sample = X_test[indices]
    y_sample = y_test[indices]
    y_pred = model.predict(X_sample).flatten()

    print("=== IMDB Sentiment Analysis Demo ===")
    print(f"{'Sample':>6}  {'True':>10}  {'Predicted':>10}  {'Prob(Pos)':>10}  {'Correct':>8}")
    print("-" * 65)
    for i, idx in enumerate(indices):
        true_sent = "Positive" if y_sample[i] == 1 else "Negative"
        pred_sent = "Positive" if y_pred[i] >= 0.5 else "Negative"
        correct = "✓" if (y_pred[i] >= 0.5) == (y_sample[i] == 1) else "✗"
        print(f"{idx:>6}  {true_sent:>10}  {pred_sent:>10}  {y_pred[i]:>10.4f}  {correct:>8}")


# ============================================================
# Unified Training Workflow
# ============================================================

def run_regression_workflow() -> Tuple[Any, Any]:
    print("=" * 60)
    print("Running Simple DNN Regression Workflow (Keras Backpropagation)")
    print("=" * 60)

    X_train, X_test, y_train, y_test = generate_regression_data()
    print(f"\nData loaded: {len(X_train)} train, {len(X_test)} test samples")

    model = build_simple_dnn(input_dim=3, hidden_units=10)
    model = compile_simple_dnn(model)
    print("\nModel built and compiled.")

    print("\nTraining...")
    history = train_simple_dnn(model, X_train, y_train)

    print("\nPlotting training history...")
    plot_training_history(history, title='DNN Regression Training Loss')

    print("\nPrediction demo:")
    predict_regression_demo(model, X_test, y_test)

    return model, history


def run_manual_backprop_workflow() -> Tuple[np.ndarray, np.ndarray, list]:
    print("=" * 60)
    print("Running Manual Backpropagation Workflow (No Keras)")
    print("=" * 60)

    X, y = generate_classification_data()
    print(f"\nData loaded: {len(X)} samples")

    W1, W2 = build_manual_nn()
    print("\nNetwork initialized.")

    print("\nTraining...")
    W1, W2, losses = train_manual_nn(X, y, W1, W2)

    print("\nPlotting training loss...")
    plot_manual_loss(losses)

    print("\nPlotting decision boundary...")
    plot_decision_boundary(X, y, W1, W2)

    print("\nPrediction demo:")
    predict_manual_demo(X, y, W1, W2)

    return W1, W2, losses


def run_cifar10_workflow() -> Tuple[Any, Any]:
    print("=" * 60)
    print("Running CIFAR-10 CNN Workflow")
    print("=" * 60)

    train_images, test_images, train_labels, test_labels = load_cifar10_data()
    print(f"\nData loaded: {len(train_images)} train, {len(test_images)} test samples")

    model = build_cifar10_cnn()
    model = compile_cifar10_cnn(model)
    print("\nModel built and compiled.")

    print("\nTraining...")
    history = train_cifar10_cnn(model, train_images, train_labels, test_images, test_labels)

    print("\nPlotting training history...")
    plot_training_history(history, title='CIFAR-10 Training Loss')
    plot_accuracy_history(history, title='CIFAR-10 Training Accuracy')

    print("\nEvaluating...")
    evaluate_cifar10(model, test_images, test_labels)

    print("\nPrediction demo:")
    predict_cifar10_demo(model, test_images, test_labels)

    return model, history


def run_catdog_workflow() -> Tuple[Any, Any]:
    print("=" * 60)
    print("Running Cat/Dog Classification CNN Workflow")
    print("=" * 60)

    x_train, x_test, y_train, y_test = load_cifar10_catdog()
    print(f"\nData loaded: {len(x_train)} train, {len(x_test)} test samples")

    model = build_catdog_cnn()
    model = compile_catdog_cnn(model)
    print("\nModel built and compiled.")

    print("\nTraining...")
    history = train_catdog_cnn(model, x_train, y_train, x_test, y_test)

    print("\nPlotting training history...")
    plot_training_history(history, title='Cat/Dog Classification Training Loss')
    plot_accuracy_history(history, title='Cat/Dog Classification Training Accuracy')

    print("\nEvaluating...")
    evaluate_catdog(model, x_test, y_test)

    print("\nPrediction demo:")
    predict_catdog_demo(model, x_test, y_test)

    return model, history


def run_imdb_lstm_workflow() -> Tuple[Any, Any]:
    print("=" * 60)
    print("Running IMDB Sentiment Analysis LSTM Workflow")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_imdb_data()
    print(f"\nData loaded: {len(X_train)} train, {len(X_test)} test samples")

    model = build_imdb_lstm()
    model = compile_imdb_lstm(model)
    print("\nModel built and compiled.")

    print("\nTraining...")
    history = train_imdb_lstm(model, X_train, y_train, X_test, y_test)

    print("\nPlotting training history...")
    plot_training_history(history, title='IMDB LSTM Training Loss')
    plot_accuracy_history(history, title='IMDB LSTM Training Accuracy')

    print("\nEvaluating...")
    evaluate_imdb(model, X_test, y_test)

    print("\nPrediction demo:")
    predict_imdb_demo(model, X_test, y_test)

    return model, history
