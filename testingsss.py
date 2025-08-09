import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import matplotlib.pyplot as plt
from math import ceil
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model

# 1) Load model
MODEL_PATH = "la_v2.h5"
model = load_model(MODEL_PATH, compile=False)
print(f"✅ Loaded model: {MODEL_PATH}")
print(f"   Input shape expected by model: {model.input_shape}")

# 2) Load MNIST test set
(_, _), (x_test, y_test) = mnist.load_data()

# 3) Normalize to [0,1]
x_test = (x_test / 255.0).astype("float32")

# 4) Prepare test data to match model input shape
def prep_x_for_model(x, input_shape):
    # input_shape like: (None, 28, 28, 1) or (None, 28, 28) or (None, 784)
    if len(input_shape) == 4:
        # (None, H, W, C)
        _, H, W, C = input_shape
        x4d = x
        if x.ndim == 3:  # (N, 28, 28)
            x4d = x[..., np.newaxis]  # (N, 28, 28, 1)
        if C == 1:
            return x4d
        elif C == 3:
            # replicate grayscale to 3 channels
            return np.repeat(x4d, 3, axis=-1)
        else:
            raise ValueError(f"Unsupported channel count C={C} for input shape {input_shape}")
    elif len(input_shape) == 3:
        # (None, H, W)
        return x  # already (N, 28, 28)
    elif len(input_shape) == 2:
        # (None, D) e.g., 784 for MLP
        D = input_shape[1]
        if D == 28 * 28:
            return x.reshape((x.shape[0], 28 * 28))
        else:
            raise ValueError(f"Unsupported flat dimension D={D}")
    else:
        raise ValueError(f"Unsupported input shape: {input_shape}")

x_test_prepped = prep_x_for_model(x_test, model.input_shape)

# 5) Predict
y_pred_probs = model.predict(x_test_prepped, verbose=0)

# Handle different output shapes:
# - For multiclass: (N, 10) → use argmax
# - For binary: (N, 1)     → threshold at 0.5
if y_pred_probs.ndim == 2 and y_pred_probs.shape[1] > 1:
    y_pred_labels = np.argmax(y_pred_probs, axis=1)
else:
    y_pred_labels = (y_pred_probs.ravel() >= 0.5).astype(int)

# y_test can be integers already; if it’s one-hot for some reason, convert:
y_test_labels = y_test if y_test.ndim == 1 else np.argmax(y_test, axis=1)

# 6) Find misclassified indices
wrong_idx = np.where(y_pred_labels != y_test_labels)[0]
print(f"\n❌ Misclassified count: {len(wrong_idx)}")

print("🔍 Errors (index, pred, true):")
for i in wrong_idx[:50]:  # print first 50 for readability
    print(f"Image {i}: pred={y_pred_labels[i]}, true={y_test_labels[i]}")

# 7) Visualize up to 35 misclassified samples in a grid
n_show = min(35, len(wrong_idx))
if n_show > 0:
    cols = min(7, n_show)
    rows = ceil(n_show / cols)
    plt.figure(figsize=(2.2*cols, 2.2*rows))
    for k in range(n_show):
        i = wrong_idx[k]
        plt.subplot(rows, cols, k + 1)
        # x_test is (N,28,28); if your model needed channels we ignore that for display
        plt.imshow(x_test[i], cmap="gray")
        plt.title(f"P:{y_pred_labels[i]} / T:{y_test_labels[i]}")
        plt.axis("off")
    plt.tight_layout()
    plt.show()
else:
    print("🎉 No misclassifications found among the first 10k MNIST test images.")


