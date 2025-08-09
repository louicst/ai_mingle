import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization
)
from tensorflow.keras.utils import to_categorical

# 1) Load data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2) Normalize to [0,1] and add channel dimension (H, W, C)
x_train = (x_train / 255.0).astype("float32")[..., np.newaxis]  # (60000, 28, 28, 1)
x_test  = (x_test  / 255.0).astype("float32")[..., np.newaxis]  # (10000, 28, 28, 1)

# 3) One-hot labels
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

# 4) CNN model
model = Sequential([
    # Block 1
    Conv2D(32, (3,3), activation="relu", padding="same", input_shape=(28, 28, 1)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation="relu", padding="same"),
    MaxPooling2D((2,2)),
    Dropout(0.25),

    # Block 2
    Conv2D(64, (3,3), activation="relu", padding="same"),
    BatchNormalization(),
    Conv2D(64, (3,3), activation="relu", padding="same"),
    MaxPooling2D((2,2)),
    Dropout(0.25),

    # Classifier head
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax"),
])

# 5) Compile
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# 6) Train
history = model.fit(
    x_train, y_train,
    epochs=12,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# 7) Evaluate
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\n✅ Test accuracy: {acc*100:.2f}%")

# 8) Save
model.save("la_v2.h5")
print("📦 Saved model: la_v2.h5")

# 9) List misclassified samples (optional)
y_test_labels = np.argmax(y_test, axis=1)
y_pred_probs = model.predict(x_test, verbose=0)
y_pred_labels = np.argmax(y_pred_probs, axis=1)
wrong_idx = np.where(y_pred_labels != y_test_labels)[0]

print(f"\n❌ Misclassified count: {len(wrong_idx)}")
for i in wrong_idx:
    print(f"Image {i}: pred={y_pred_labels[i]}, true={y_test_labels[i]}")

# 10) Visualize a few mistakes (optional)
if len(wrong_idx) > 0:
    plt.figure(figsize=(12, 6))
    for k, i in enumerate(wrong_idx[:35]):
        plt.subplot(1, 35, k+1)
        plt.imshow(x_test[i].squeeze(), cmap="gray")
        plt.title(f"P:{y_pred_labels[i]} / T:{y_test_labels[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()