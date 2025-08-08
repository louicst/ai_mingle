import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# Charger la base MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Afficher la forme des données
print("x_train shape:", x_train.shape)  # (60000, 28, 28)
print("y_train shape:", y_train.shape)  # (60000,)
for i in range(10000, 10010) :
    # Sélectionner un chiffre
    index = i
    image = x_train[index]
    label = y_train[index]

    # Afficher le label
    print("Label :", label)

    # Afficher l’image
    plt.imshow(image, cmap="gray")
    plt.title(f"Chiffre : {label}")
    plt.axis("off")
    plt.show()