import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# 1. Charger les données MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2. Normaliser les pixels (entre 0 et 1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Convertir les labels en one-hot encoding
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# 4. Créer le modèle MLP (réseau de neurones simple)
model = Sequential([
    Flatten(input_shape=(28, 28)),       # Transforme l'image 28x28 en vecteur 784
    Dense(128, activation='relu'),       # Couche dense avec 128 neurones
    Dense(64, activation='relu'),        # Couche dense avec 64 neurones
    Dense(10, activation='softmax')      # 10 neurones (1 pour chaque chiffre), softmax = probas, normalisation probabiliste d'une pondération : [2.0, 1.0, 0.1] --> [0.65, 0.24, 0.11]
])

# 5. Compiler le modèle
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 6. Entraîner le modèle
model.fit(
    x_train, y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1  # 10% des données d'entraînement pour validation
)

# 7. Évaluer le modèle
loss, accuracy = model.evaluate(x_test, y_test)
print(f"\n✅ Précision sur le jeu de test : {accuracy * 100:.2f}%")

# 8. Sauvegarder le modèle
model.save("mnist_model.h5")
print("📦 Modèle sauvegardé sous mnist_model.h5")