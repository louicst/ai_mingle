from tensorflow.keras.datasets import mnist
import warnings


# Téléchargement automatique (si pas déjà local)
(x_train, y_train), (x_test, y_test) = mnist.load_data()

warnings.filterwarnings("ignore", module="google.protobuf")
