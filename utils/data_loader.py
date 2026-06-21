"""
Chargement et préparation des données Fashion-MNIST
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import config

def get_data_loaders(batch_size=config.BATCH_SIZE):
    """
    Charge Fashion-MNIST et crée les DataLoaders pour train/validation/test
    
    Retourne:
        train_loader, val_loader, test_loader
    """
    
    # Transformations pour normaliser les images
    transform = transforms.Compose([
        transforms.ToTensor(),  # Convertit en tenseur [0,1]
        transforms.Normalize(mean=(0.5,), std=(0.5,))  # Normalise [-1,1]
    ])
    
    # Téléchargement du dataset
    full_train = datasets.FashionMNIST(
        root=config.DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )
    
    test_dataset = datasets.FashionMNIST(
        root=config.DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )
    
    # Split train/validation (85% train, 15% validation)
    train_size = int(0.85 * len(full_train))
    val_size = len(full_train) - train_size
    train_dataset, val_dataset = random_split(
        full_train, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.RANDOM_SEED)
    )
    
    # Création des DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

def get_dataloader_for_model(loader, model_type='mlp'):
    """
    Adapte les données pour chaque type de modèle
    
    Args:
        loader: DataLoader original
        model_type: 'mlp', 'cnn', 'rnn'
    
    Retourne:
        Générateur avec les données formatées
    """
    # Pour MLP: les images sont aplaties
    if model_type == 'mlp':
        for images, labels in loader:
            images = images.view(images.size(0), -1)  # (batch, 784)
            yield images, labels
    else:
        for images, labels in loader:
            yield images, labels

# Exemple d'utilisation
if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_data_loaders()
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    images, labels = next(iter(train_loader))
    print(f"Image shape: {images.shape}")  # (batch, 1, 28, 28)