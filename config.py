"""
Configuration globale du projet Fashion-MNIST
Centralise tous les paramètres pour les trois modèles
"""

# Paramètres généraux
RANDOM_SEED = 42
NUM_CLASSES = 10
IMAGE_SIZE = 28
IMAGE_CHANNELS = 1

# Paramètres des données
BATCH_SIZE = 64
NUM_WORKERS = 2

# Paramètres d'entraînement
EPOCHS = 15
LEARNING_RATE = 0.001
LEARNING_RATE_CNN = 0.001
LEARNING_RATE_RNN = 0.001

# Paramètres MLP
MLP_HIDDEN_SIZES = [256, 128]

# Paramètres CNN
CNN_CONV_CHANNELS = [32, 64]  # Nombre de filtres par couche
CNN_KERNEL_SIZE = 3
CNN_POOL_SIZE = 2

# Paramètres RNN
RNN_HIDDEN_SIZE = 128
RNN_NUM_LAYERS = 2
RNN_DROPOUT = 0.2

# Classes Fashion-MNIST
CLASSES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]

# Device
DEVICE = 'cuda'  # 'cuda' ou 'cpu' (sera détecté automatiquement)

# Chemins
DATA_DIR = './data'
MODELS_DIR = './models'
RESULTS_DIR = './results'